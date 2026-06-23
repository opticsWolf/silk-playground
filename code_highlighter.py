"""Lightweight code-block highlighter for QTextEdit.

Renders fenced code blocks as full-width highlighted paragraphs.
Uses QTextBlockFormat for the background (covers full widget width) and
QTextCharFormat for token colours inside the block.

Modes:
* **Streaming** — ``feed()`` buffers code and re-lexes on every delta.
* **Batch**     — ``render()`` processes complete text in one pass.

No invisible markers, no position tracking, no fragile find/replace.
"""
import re

from PySide6.QtGui import (
    QTextCursor, QTextCharFormat, QTextBlockFormat, QColor, QFont,
)

import carthamin
import theme

# Legacy fallbacks (used only if the palette-aware theme can't be consulted).
CODE_BG = "#1e1e1e"
FENCE_COLOR = "#75715e"


class CodeHighlighter:
    """Minimal highlighter: full-width code blocks via QTextBlockFormat."""

    _FENCE_RE = re.compile(
        r"^[ \t]*(`{3,}|~{3,})([^\n\r]*)[\n\r]?", re.MULTILINE
    )
    _CLOSE_RE = re.compile(
        r"^[ \t]*(`{3,}|~{3,})\s*[\n\r]?", re.MULTILINE
    )

    def __init__(self):
        self._in_code = False          # are we inside a streaming code block?
        self._buf = ""                 # raw code accumulated so far
        self._lang = "text"            # declared language
        # Match the syntax theme + backdrop to the active light/dark palette.
        try:
            self._style = carthamin.get_style_by_name(theme.code_style_name())
        except Exception:
            self._style = carthamin.get_style_by_name("monokai")
        self._code_bg = theme.code_background()
        self._fence_color = theme.fence_color()
        self._mono_font = self._make_mono_font()
        self._block_fmt = self._make_block_fmt()

    # ── helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _make_mono_font() -> QFont:
        """A fixed-pitch font that resolves to a real monospace on any platform.

        Seeds from the OS's standard fixed-width font for a native feel and
        asserts the Monospace style hint + fixed pitch, so even if a named
        family is missing Qt substitutes another monospace face rather than a
        proportional default.
        """
        try:
            from PySide6.QtGui import QFontDatabase
            font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        except Exception:
            font = QFont("Courier New")
        font.setStyleHint(QFont.StyleHint.Monospace)
        font.setFixedPitch(True)
        if font.pointSizeF() <= 0:
            font.setPointSizeF(10.0)
        return font

    def _make_block_fmt(self) -> QTextBlockFormat:
        """Block format that paints the full line/paragraph width."""
        fmt = QTextBlockFormat()
        fmt.setBackground(self._code_bg)
        # Slight padding feel: indent the text a few pixels
        fmt.setLeftMargin(6)
        fmt.setRightMargin(6)
        fmt.setTopMargin(2)
        fmt.setBottomMargin(2)
        return fmt

    def _code_char_fmt(self, color=None) -> QTextCharFormat:
        fmt = QTextCharFormat()
        fmt.setFont(self._mono_font)
        if color is not None:
            fmt.setForeground(color if isinstance(color, QColor) else QColor(color))
        return fmt

    def _fence_char_fmt(self) -> QTextCharFormat:
        return self._code_char_fmt(self._fence_color)

    def _insert_code_tokens(self, cursor: QTextCursor, code: str, lang: str) -> None:
        """Lex *code* and insert colourised tokens at cursor."""
        try:
            tokens = carthamin.lex(code, lang)
        except Exception:
            tokens = [(carthamin.Token.Text, code)]

        for token_type, text in tokens:
            # Line breaks are owned by the block layout (``_insert_code`` calls
            # ``insertBlock`` between lines), so drop any newline characters the
            # lexer emits as trailing tokens — otherwise each one spawns a
            # duplicate empty block and the code renders double-spaced.
            text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "")
            if not text:
                continue
            fmt = self._code_char_fmt()
            attrs = self._style.style_for_token(token_type)
            if attrs:
                col = attrs.get("color")
                if col:
                    # Pygments/carthamin yields bare hex ("f8f8f2"); QColor needs
                    # the leading '#', otherwise the colour silently won't apply.
                    if not col.startswith("#"):
                        col = "#" + col
                    fmt.setForeground(QColor(col))
                if attrs.get("bold"):
                    f = fmt.font()
                    f.setBold(True)
                    fmt.setFont(f)
                if attrs.get("italic"):
                    f = fmt.font()
                    f.setItalic(True)
                    fmt.setFont(f)
            cursor.insertText(text, fmt)

    @staticmethod
    def _detect_lang(code: str, declared: str = "") -> str:
        if declared and declared != "text":
            return declared
        lower = code[:500].lower()
        clues = [
            ("import ", "python"), ("def ", "python"), ("print(", "python"),
            ("fn ", "rust"), ("let ", "rust"), ("pub ", "rust"),
            ("function ", "javascript"), ("const ", "javascript"),
            ("public class", "java"), ("system.out", "java"),
            ("int main", "c"), ("printf(", "c"), ("#include", "c"),
            ("select ", "sql"), ("create table", "sql"),
            ("div>", "html"), ("<html", "html"),
        ]
        for clue, lang in clues:
            if clue in lower:
                return lang
        return "text"

    # ── streaming API ────────────────────────────────────────────────────

    def feed(self, delta: str, cursor: QTextCursor) -> None:
        """Process a streaming text delta.

        Call for every chunk of assistant output.  ``cursor`` must be at
        the end of the document.
        """
        if self._in_code:
            self._feed_in_code(delta, cursor)
            return

        # Not in code — scan for an opening fence
        m = self._FENCE_RE.search(delta)
        if not m:
            cursor.insertText(delta)
            return

        # Text before the fence
        prefix = delta[:m.start()]
        if prefix:
            cursor.insertText(prefix)

        # Fence line
        fence_line = delta[m.start():m.end()]
        self._insert_fence_line(cursor, fence_line)

        # Enter code mode
        self._in_code = True
        self._buf = ""
        self._lang = m.group(2).strip() or "text"

        # Remainder after the fence
        after = delta[m.end():]
        if after:
            self._feed_in_code(after, cursor)

    def _feed_in_code(self, delta: str, cursor: QTextCursor) -> None:
        """Handle text while inside a code block (streaming)."""
        # Look for a closing fence in the new delta
        close_m = self._CLOSE_RE.search(delta)
        if close_m:
            # Everything before the closing fence is more code
            code_part = delta[:close_m.start()]
            self._buf += code_part

            # Re-highlight the full buffered code
            self._rewrite_code_block(cursor)

            # Exit code mode
            self._in_code = False

            # Insert the closing fence line
            fence_line = delta[close_m.start():close_m.end()]
            self._insert_fence_line(cursor, fence_line)

            # Text after the closing fence (plain)
            after = delta[close_m.end():]
            self._buf = ""
            self._lang = "text"
            if after:
                cursor.insertText(after)
            return

        # No closing fence — just more code
        self._buf += delta
        self._rewrite_code_block(cursor)

    def _insert_fence_line(self, cursor: QTextCursor, text: str) -> None:
        """Insert a fence line with the dark block background."""
        cursor.setBlockFormat(self._block_fmt)
        cursor.insertText(text.rstrip("\n\r"), self._fence_char_fmt())
        cursor.insertBlock()
        cursor.setBlockFormat(QTextBlockFormat())  # reset for next block

    def _rewrite_code_block(self, cursor: QTextCursor) -> None:
        """Delete the current code-block contents and re-insert highlighted tokens.

        We keep the opening fence (already in the doc) and only replace the
        code that follows it.  The cursor is assumed to be at the end of the
        document when this is called.
        """
        # Find the opening fence block — it is the last block that has our
        # code background and contains a fence pattern.
        doc = cursor.document()
        block = doc.lastBlock()

        # Walk backwards to find the block that starts the current code region.
        # The opening fence was inserted as a separate block, then we inserted
        # code blocks after it. We want to delete all blocks from the first
        # code block up to the current end, then re-insert.
        fence_block = None
        code_start_block = None
        while block.isValid():
            bg = block.blockFormat().background()
            if bg.color() == QColor(CODE_BG):
                txt = block.text()
                if self._FENCE_RE.match(txt) and fence_block is None:
                    fence_block = block
                    # The code starts in the next block
                    nxt = block.next()
                    if nxt.isValid():
                        code_start_block = nxt
                    break
            block = block.previous()

        if fence_block is None or code_start_block is None:
            # Fallback: just append highlighted code
            self._insert_code(cursor)
            return

        # Select from code_start_block to end of doc and delete
        sel_cursor = QTextCursor(doc)
        sel_cursor.setPosition(code_start_block.position())
        sel_cursor.movePosition(QTextCursor.End, QTextCursor.KeepAnchor)
        sel_cursor.removeSelectedText()

        # Position our working cursor at the end (after the fence block)
        cursor.setPosition(sel_cursor.position())
        self._insert_code(cursor)

    def _insert_code(self, cursor: QTextCursor) -> None:
        """Insert the buffered code as one or more highlighted blocks."""
        if not self._buf:
            return
        lang = self._detect_lang(self._buf, self._lang)
        lines = self._buf.split("\n")
        for i, line in enumerate(lines):
            cursor.setBlockFormat(self._block_fmt)
            self._insert_code_tokens(cursor, line, lang)
            if i < len(lines) - 1:
                cursor.insertBlock()
        cursor.setBlockFormat(QTextBlockFormat())  # reset after code block

    def flush(self, cursor: QTextCursor) -> None:
        """Call when the stream ends — finalises any unclosed code block."""
        if self._in_code:
            self._rewrite_code_block(cursor)
            self._in_code = False
            self._buf = ""
            self._lang = "text"

    # ── batch API ───────────────────────────────────────────────────────

    def render(self, text: str, cursor: QTextCursor) -> None:
        """Render a complete text with all code blocks highlighted."""
        pos = 0
        while True:
            m = self._FENCE_RE.search(text, pos)
            if not m:
                break

            # Plain text before this fence
            plain = text[pos:m.start()]
            if plain:
                cursor.insertText(plain)

            fence_line = text[m.start():m.end()]
            declared = m.group(2).strip() or "text"
            fence_char = m.group(1)[0]
            fence_len = len(m.group(1))

            # Find matching close: same char, >= same length
            search_start = m.end()
            close_m = None
            for cand in self._CLOSE_RE.finditer(text, search_start):
                cand_char = cand.group(1)[0]
                cand_len = len(cand.group(1))
                if cand_char == fence_char and cand_len >= fence_len:
                    close_m = cand
                    break

            if close_m is None:
                # Unclosed block — treat rest as code
                code = text[m.end():]
                pos = len(text)
            else:
                code = text[m.end():close_m.start()]
                pos = close_m.end()

            # Insert fence + code + close
            self._insert_fence_line(cursor, fence_line)
            self._buf = code
            self._lang = declared
            self._insert_code(cursor)
            self._buf = ""

            if close_m is not None:
                close_line = text[close_m.start():close_m.end()]
                self._insert_fence_line(cursor, close_line)

        # Trailing plain text
        if pos < len(text):
            cursor.insertText(text[pos:])