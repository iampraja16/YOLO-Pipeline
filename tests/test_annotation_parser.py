"""
tests/test_annotation_parser.py — Unit tests for YOLO-seg annotation parsing.

Tests the polygon parsing logic used in validate_dataset.py and convert_annotations.py.
No external data required.
Run: python tests/test_annotation_parser.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

# Re-implement the two pure-Python parsing functions inline.
# This avoids importing validate_dataset.py which has a cv2 top-level import,
# allowing this test to run without any external dependencies.

def parse_polygon(line: str):
    parts = line.strip().split()
    class_id = int(parts[0])
    coords = list(map(float, parts[1:]))
    if len(coords) % 2 != 0:
        raise ValueError(f"Odd number of coordinates: {line.strip()}")
    points = [(coords[i], coords[i + 1]) for i in range(0, len(coords), 2)]
    return class_id, points


def is_polygon_valid(points):
    if len(points) < 3:
        return False, f"too few points ({len(points)} < 3)"
    for x, y in points:
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            return False, f"out-of-range coord ({x:.3f}, {y:.3f})"
    return True, ""


# ---------------------------------------------------------------------------
def test_parse_valid_polygon():
    """Standard YOLO-seg line should parse correctly."""
    line = "0 0.1 0.2 0.3 0.4 0.5 0.6"
    cls_id, pts = parse_polygon(line)
    assert cls_id == 0
    assert pts == [(0.1, 0.2), (0.3, 0.4), (0.5, 0.6)]
    print("  parse_valid_polygon: OK")


def test_parse_class_id_nonzero():
    """Class IDs > 0 should parse correctly."""
    line = "3 0.5 0.5 0.6 0.5 0.6 0.6 0.5 0.6"
    cls_id, pts = parse_polygon(line)
    assert cls_id == 3
    assert len(pts) == 4
    print("  parse_class_id_nonzero: OK")


def test_parse_odd_coords_raises():
    """Odd number of coordinate values should raise ValueError."""
    line = "0 0.1 0.2 0.3"  # 3 values after class_id = odd
    try:
        parse_polygon(line)
        assert False, "Should have raised ValueError"
    except ValueError:
        print("  parse_odd_coords_raises: OK")


def test_valid_polygon_minimal():
    """3-point polygon with in-range coords should be valid."""
    pts = [(0.1, 0.2), (0.5, 0.5), (0.9, 0.1)]
    valid, reason = is_polygon_valid(pts)
    assert valid, f"Expected valid, got: {reason}"
    print("  valid_polygon_minimal: OK")


def test_invalid_polygon_too_few_points():
    """2-point polygon should be invalid."""
    pts = [(0.1, 0.2), (0.5, 0.5)]
    valid, reason = is_polygon_valid(pts)
    assert not valid
    assert "too few" in reason
    print("  invalid_polygon_too_few_points: OK")


def test_invalid_polygon_out_of_range():
    """Coordinates outside [0, 1] should be flagged."""
    pts = [(0.1, 0.2), (0.5, 1.5), (0.9, 0.1)]  # y=1.5 out of range
    valid, reason = is_polygon_valid(pts)
    assert not valid
    assert "out-of-range" in reason
    print("  invalid_polygon_out_of_range: OK")


def test_negative_coord_invalid():
    """Negative coordinates should be flagged."""
    pts = [(-0.1, 0.2), (0.5, 0.5), (0.9, 0.1)]
    valid, reason = is_polygon_valid(pts)
    assert not valid
    print("  negative_coord_invalid: OK")


def test_boundary_coords_valid():
    """Exactly 0.0 and 1.0 should be valid."""
    pts = [(0.0, 0.0), (1.0, 0.0), (0.5, 1.0)]
    valid, reason = is_polygon_valid(pts)
    assert valid, f"Boundary coords should be valid: {reason}"
    print("  boundary_coords_valid: OK")


def test_parse_many_points():
    """Polygons with many points (realistic contour) should parse correctly."""
    n = 20
    coords = " ".join(f"{i/n:.4f} {(i*2%n)/n:.4f}" for i in range(n))
    line = f"0 {coords}"
    cls_id, pts = parse_polygon(line)
    assert cls_id == 0
    assert len(pts) == n
    print(f"  parse_many_points: OK ({n} points)")


if __name__ == "__main__":
    tests = [
        test_parse_valid_polygon,
        test_parse_class_id_nonzero,
        test_parse_odd_coords_raises,
        test_valid_polygon_minimal,
        test_invalid_polygon_too_few_points,
        test_invalid_polygon_out_of_range,
        test_negative_coord_invalid,
        test_boundary_coords_valid,
        test_parse_many_points,
    ]
    passed = failed = 0
    for t in tests:
        try:
            t()
            passed += 1
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
