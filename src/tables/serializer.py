"""Table serialization — convert recognized table structures to HTML, CSV, JSON.

Takes a TableStructure with cells and text content and produces
structured output in multiple formats for downstream consumption.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from dataclasses import dataclass
from typing import Optional

from .structure import Cell, TableStructure


@dataclass
class SerializedTable:
    """A table serialized into multiple output formats."""

    html: str
    csv_text: str
    json_data: list[list[str]]
    markdown: str


class TableSerializer:
    """Convert table structures to various output formats.

    Args:
        include_empty_cells: Whether to include cells with no text.
        html_class: CSS class for the HTML table element.
    """

    def __init__(
        self,
        include_empty_cells: bool = True,
        html_class: str = "extracted-table",
    ) -> None:
        self.include_empty_cells = include_empty_cells
        self.html_class = html_class

    def serialize(self, structure: TableStructure) -> SerializedTable:
        """Serialize a table structure to all supported formats.

        Args:
            structure: Recognized table structure with cells.

        Returns:
            SerializedTable with HTML, CSV, JSON, and Markdown representations.
        """
        grid = self._build_grid(structure)
        return SerializedTable(
            html=self._to_html(grid, structure),
            csv_text=self._to_csv(grid),
            json_data=grid,
            markdown=self._to_markdown(grid),
        )

    def _build_grid(self, structure: TableStructure) -> list[list[str]]:
        """Build a 2D text grid from the cell list.

        Args:
            structure: Table structure with cells.

        Returns:
            2D list of cell text values.
        """
        grid = [["" for _ in range(structure.num_cols)] for _ in range(structure.num_rows)]
        for cell in structure.cells:
            if 0 <= cell.row < structure.num_rows and 0 <= cell.col < structure.num_cols:
                grid[cell.row][cell.col] = cell.text.strip()
        return grid

    def _to_html(self, grid: list[list[str]], structure: TableStructure) -> str:
        """Convert grid to HTML table.

        Args:
            grid: 2D text grid.
            structure: Original structure for span information.

        Returns:
            HTML string.
        """
        span_map: dict[tuple[int, int], Cell] = {}
        for cell in structure.cells:
            span_map[(cell.row, cell.col)] = cell

        lines = [f'<table class="{self.html_class}">']
        skip_cells: set[tuple[int, int]] = set()

        for r in range(len(grid)):
            lines.append("  <tr>")
            for c in range(len(grid[r])):
                if (r, c) in skip_cells:
                    continue
                cell = span_map.get((r, c))
                text = grid[r][c] if r < len(grid) and c < len(grid[r]) else ""
                if not self.include_empty_cells and not text:
                    text = "&nbsp;"
                attrs = ""
                if cell and cell.row_span > 1:
                    attrs += f' rowspan="{cell.row_span}"'
                    for dr in range(1, cell.row_span):
                        for dc in range(cell.col_span):
                            skip_cells.add((r + dr, c + dc))
                if cell and cell.col_span > 1:
                    attrs += f' colspan="{cell.col_span}"'
                    for dc in range(1, cell.col_span):
                        skip_cells.add((r, c + dc))

                tag = "th" if r == 0 else "td"
                lines.append(f"    <{tag}{attrs}>{_escape_html(text)}</{tag}>")
            lines.append("  </tr>")
        lines.append("</table>")
        return "\n".join(lines)

    @staticmethod
    def _to_csv(grid: list[list[str]]) -> str:
        """Convert grid to CSV string.

        Args:
            grid: 2D text grid.

        Returns:
            CSV formatted string.
        """
        output = io.StringIO()
        writer = csv.writer(output)
        for row in grid:
            writer.writerow(row)
        return output.getvalue()

    @staticmethod
    def _to_markdown(grid: list[list[str]]) -> str:
        """Convert grid to Markdown table.

        Args:
            grid: 2D text grid.

        Returns:
            Markdown table string.
        """
        if not grid:
            return ""
        col_widths = [
            max(len(grid[r][c]) for r in range(len(grid)))
            for c in range(len(grid[0]))
        ]
        col_widths = [max(w, 3) for w in col_widths]

        lines: list[str] = []
        for r, row in enumerate(grid):
            cells = [row[c].ljust(col_widths[c]) for c in range(len(row))]
            lines.append("| " + " | ".join(cells) + " |")
            if r == 0:
                sep = ["-" * col_widths[c] for c in range(len(row))]
                lines.append("| " + " | ".join(sep) + " |")
        return "\n".join(lines)

    def serialize_multiple(
        self, structures: list[TableStructure]
    ) -> list[SerializedTable]:
        """Serialize multiple tables.

        Args:
            structures: List of table structures.

        Returns:
            List of serialized tables.
        """
        return [self.serialize(s) for s in structures]


def _escape_html(text: str) -> str:
    """Escape HTML special characters."""
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def compute_teds(predicted_html: str, ground_truth_html: str) -> float:
    """Compute Tree Edit Distance Similarity (TEDS) between two HTML tables.

    Simplified version that compares cell content and structure.

    Args:
        predicted_html: Predicted HTML table string.
        ground_truth_html: Ground truth HTML table string.

    Returns:
        TEDS score in [0, 1] where 1 is perfect match.
    """
    pred_cells = _extract_cells_from_html(predicted_html)
    gt_cells = _extract_cells_from_html(ground_truth_html)

    if not gt_cells and not pred_cells:
        return 1.0
    if not gt_cells or not pred_cells:
        return 0.0

    max_len = max(len(pred_cells), len(gt_cells))
    matches = 0
    for i in range(min(len(pred_cells), len(gt_cells))):
        if pred_cells[i].strip() == gt_cells[i].strip():
            matches += 1

    return matches / max_len


def _extract_cells_from_html(html: str) -> list[str]:
    """Extract cell text content from an HTML table string."""
    cells: list[str] = []
    i = 0
    while i < len(html):
        for tag in ("<td>", "<th>", "<td ", "<th "):
            if html[i:].startswith(tag):
                close_bracket = html.index(">", i)
                close_tag = "</td>" if "td" in tag else "</th>"
                end = html.find(close_tag, close_bracket)
                if end >= 0:
                    cells.append(html[close_bracket + 1:end])
                    i = end + len(close_tag)
                    break
        else:
            i += 1
    return cells


def main() -> None:
    """CLI entrypoint for table serialization."""
    parser = argparse.ArgumentParser(description="Serialize table structure to various formats")
    parser.add_argument("--input", type=str, required=True, help="Table structure JSON")
    parser.add_argument("--format", choices=["html", "csv", "json", "markdown"], default="html")
    parser.add_argument("--output", type=str, default=None, help="Output file path")
    args = parser.parse_args()

    with open(args.input) as f:
        data = json.load(f)

    cells = [
        Cell(row=c["row"], col=c["col"], row_span=c.get("row_span", 1),
             col_span=c.get("col_span", 1), bbox=tuple(c["bbox"]), text=c.get("text", ""))
        for c in data["cells"]
    ]
    structure = TableStructure(
        num_rows=data["num_rows"],
        num_cols=data["num_cols"],
        row_separators=data.get("row_separators", []),
        col_separators=data.get("col_separators", []),
        cells=cells,
    )

    serializer = TableSerializer()
    result = serializer.serialize(structure)

    format_map = {
        "html": result.html,
        "csv": result.csv_text,
        "json": json.dumps(result.json_data, indent=2),
        "markdown": result.markdown,
    }
    output_text = format_map[args.format]

    if args.output:
        with open(args.output, "w") as f:
            f.write(output_text)
        print(f"Table saved to {args.output}")
    else:
        print(output_text)


if __name__ == "__main__":
    main()
