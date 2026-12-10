"""Structure-aware chunking: headings from font sizes, tables kept whole, section context."""
import pytest
from fpdf import FPDF

from pdfsum.document import Document, Page
from pdfsum.extraction import extract_text
from pdfsum.structure import Block, clean_rows, looks_like_heading, numbering_level, table_block, table_lines, text_blocks

ROWS = [("Year", "Trips", "Members"), ("2023", "215,000", "9,100"), ("2024", "410,000", "18,200")]


@pytest.fixture(scope="module")
def report_pdf(tmp_path_factory):
    path = tmp_path_factory.mktemp("structure") / "report.pdf"
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 10, "Riverton Bike Share Annual Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(0, 6, "Riders made 410,000 trips in 2024. The network grew to 120 stations across the city.")
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 9, "Ridership by Year", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    with pdf.table() as table:
        for values in ROWS:
            row = table.row()
            for value in values:
                row.cell(value)
    pdf.multi_cell(0, 6, "Membership doubled because of the new student plan.")
    pdf.add_page()
    pdf.multi_cell(0, 6, "The section continues here. Fares covered most of the operating costs.")
    pdf.output(str(path))
    return path


def test_headings_and_tables_are_found_in_a_pdf(report_pdf):
    blocks = extract_text(report_pdf).pages[0].blocks
    assert [b.kind for b in blocks] == ["heading", "text", "heading", "table", "text"]
    assert blocks[0].text == "Riverton Bike Share Annual Report" and blocks[0].level == 1
    assert blocks[2].text == "Ridership by Year" and blocks[2].level == 2  # smaller font: lower level
    assert blocks[3].rows == tuple(ROWS)
    assert "Year: 2024; Trips: 410,000; Members: 18,200" in blocks[3].text


def test_passages_follow_sections_and_keep_table_rows_whole(report_pdf):
    document = Document.from_extraction("report.pdf", extract_text(report_pdf))
    passages = document.passages()
    table = [p for p in passages if p.kind == "table"]
    assert [p.text for p in table] == ["Year: 2023; Trips: 215,000; Members: 9,100",
                                       "Year: 2024; Trips: 410,000; Members: 18,200"]
    assert table[0].context == "Riverton Bike Share Annual Report > Ridership by Year"
    # The section path carries over to page 2, which has no heading of its own.
    page2 = [p for p in passages if p.page == 2]
    assert page2 and page2[0].context.endswith("Ridership by Year")
    assert table[0].contextual_text.startswith("Riverton Bike Share Annual Report > Ridership by Year ... ")


def test_detection_can_be_switched_off(report_pdf, env_settings):
    env_settings(DETECT_TABLES="False")
    kinds = [b.kind for b in extract_text(report_pdf).pages[0].blocks]
    assert "table" not in kinds and "heading" in kinds


def test_blocks_survive_the_round_trip_through_json():
    block = table_block(ROWS)
    assert Block.from_dict(block.to_dict()) == block
    heading = Block("heading", "Results", 2)
    assert Block.from_dict(heading.to_dict()) == heading


@pytest.mark.parametrize("line, level", [
    ("2.1 Results", 2), ("3 Methods and Data", 1), ("IV. Discussion", 1), ("Chapter 2 The Network", 1),
    ("2024 was a good year for riders", 0), ("3 apples", 0),
])
def test_numbering_level(line, level):
    assert numbering_level(line) == level


def test_a_numbered_sentence_is_not_a_heading():
    assert not looks_like_heading("1. Buy the milk.")


def test_text_rules_find_numbered_and_capitalised_headings():
    text = "EXECUTIVE SUMMARY\nRiders made 410,000 trips.\n2.1 Ridership\nTrips doubled.\nNot a heading line here"
    blocks = text_blocks(text)
    assert [(b.kind, b.text) for b in blocks if b.kind == "heading"] == [
        ("heading", "EXECUTIVE SUMMARY"), ("heading", "2.1 Ridership")]
    assert blocks[-1].text.endswith("Not a heading line here")


def test_text_rules_ignore_sentences_and_numbers():
    assert all(b.kind == "text" for b in text_blocks("This is a sentence.\n12,345\nA. B.\n"))


def test_table_cleaning():
    assert clean_rows([["a ", None, ""], [], ["b", "c\n d", ""]]) == (("a", ""), ("b", "c d"))
    assert table_block([["only one row", "x"]]) is None
    assert table_block([["one column"], ["two"]]) is None
    assert table_lines((("Name", ""), ("Ann", "x"))) == ["Name: Ann; x"]


def test_every_table_row_is_one_passage():
    rows = [("Item", "Description")] + [(f"Item {i}", "word " * 30) for i in range(20)]
    page = Page(1, "", "native", (Block("heading", "Inventory", 1), table_block(rows)))
    passages = Document("t", [page]).passages(max_chars=900)
    assert len(passages) == 20 and all(p.kind == "table" and p.context == "Inventory" for p in passages)
    assert passages[3].text.startswith("Item: Item 3; Description: word")


def test_pages_without_blocks_use_the_old_windows():
    document = Document.from_texts("t", ["One. Two. Three. Four."])
    assert [p.context for p in document.passages()] == ["One.", "One."]
