import unittest
from types import SimpleNamespace

from export_docling_layout_blocks import collect_blocks


def fake_item(type_name: str, ref: str, text: str, bbox: tuple[float, float, float, float]):
    bbox_obj = SimpleNamespace(l=bbox[0], t=bbox[1], r=bbox[2], b=bbox[3])
    prov = [SimpleNamespace(page_no=1, bbox=bbox_obj)]
    cls = type(type_name, (), {})
    item = cls()
    item.self_ref = ref
    item.text = text
    item.prov = prov
    return item


class FakeDocument:
    def __init__(self, items):
        self._items = items
        self.pages = {1: SimpleNamespace(size=SimpleNamespace(width=612, height=792))}

    def iterate_items(self, with_groups=False):
        del with_groups
        for item in self._items:
            yield item, 0


class LayoutReadingOrderTests(unittest.TestCase):
    def test_document_tree_order_wins_over_page_coordinates(self) -> None:
        left_bottom = fake_item("TextItem", "#/texts/1", "left continuation", (40, 200, 280, 100))
        right_top = fake_item("TextItem", "#/texts/2", "right column", (320, 700, 570, 600))
        document = FakeDocument([left_bottom, right_top])
        rows = collect_blocks(document, "paper.pdf", [], [])
        self.assertEqual([row["text"] for row in rows], ["left continuation", "right column"])
        self.assertEqual([row["sequence_no"] for row in rows], [1, 2])


if __name__ == "__main__":
    unittest.main()
