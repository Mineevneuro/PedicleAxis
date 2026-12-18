"""Check the first #266 evaluator case with an analytic clearance function."""

import argparse
from importlib import import_module
from math import degrees, hypot, isclose


def cylinder_clearance_lower_bound(point):
    x, y, _ = point
    return max(0.0, 5.0 - hypot(x, y))


def check_centered_cylinder(evaluate):
    result = evaluate(
        entry_lps=(0.0, 0.0, 0.0),
        direction_lps=(0.0, 0.0, 1.0),
        radius_mm=2.0,
        length_mm=20.0,
        s0_mm=10.0,
        max_step_mm=1.0,
        clearance_lower_bound=cylinder_clearance_lower_bound,
    )
    if result is None:
        raise AssertionError("Expected a certificate for the centered analytic cylinder")
    bound_rad, limiting_depth_mm = result
    bound_deg = degrees(bound_rad)
    if not isclose(bound_deg, 6.991627264779726, rel_tol=0.0, abs_tol=1e-6):
        raise AssertionError(f"Expected 6.991627° with sampling correction, got {bound_deg:.8f}°")
    if not isclose(limiting_depth_mm, 20.0, rel_tol=0.0, abs_tol=1e-9):
        raise AssertionError(f"Expected limiting depth 20 mm, got {limiting_depth_mm} mm")
    print(f"PASS: bound {bound_deg:.6f}°, limiting depth {limiting_depth_mm:g} mm")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", help="Evaluator callable as module:function")
    args = parser.parse_args()
    module_name, separator, function_name = args.target.partition(":")
    if not separator or not module_name or not function_name:
        parser.error("target must be module:function")
    evaluate = getattr(import_module(module_name), function_name)
    check_centered_cylinder(evaluate)


if __name__ == "__main__":
    main()
