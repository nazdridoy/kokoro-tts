import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ebooklib import epub

from kokoro_tts import extract_chapters_from_epub


class EpubTocTest(unittest.TestCase):
    def extract(self, filename, content, links):
        """Write and read a book with a separate NCX table of contents."""
        book = epub.EpubBook()
        book.set_title("Sample")
        book.set_language("en")
        chapter = epub.EpubHtml(title="Document", file_name=filename)
        chapter.content = content
        book.add_item(chapter)
        book.add_item(epub.EpubNcx())
        book.spine = [chapter]
        book.toc = [
            epub.Link(href, title, f"link-{i}")
            for i, (href, title) in enumerate(links)
        ]

        with TemporaryDirectory() as directory:
            path = str(Path(directory) / "sample.epub")
            epub.write_epub(path, book)
            chapters = extract_chapters_from_epub(path)
        return [(c["title"], c["content"]) for c in chapters]

    def test_encoded_filename(self):
        for name, href in [
            ("CR!chapter.xhtml", "CR%21chapter.xhtml"),
            ("part#1.xhtml", "part%231.xhtml"),
        ]:
            with self.subTest(name=name):
                chapters = self.extract(name, "<p>Intro</p>", [(href, "Opening")])
                self.assertEqual(chapters, [("Opening", "Intro")])

    def test_encoded_fragments_in_same_document(self):
        chapters = self.extract(
            "part+1.xhtml",
            '<p id="café">First</p><p id="end!">Second</p>',
            [("part+1.xhtml#caf%C3%A9", "A"), ("part%2B1.xhtml#end%21", "B")],
        )
        self.assertEqual(chapters, [("A", "First"), ("B", "Second")])

    def test_plain_link(self):
        chapters = self.extract(
            "part.xhtml", '<p id="start">Text</p>', [("part.xhtml#start", "Title")]
        )
        self.assertEqual(chapters, [("Title", "Text")])
