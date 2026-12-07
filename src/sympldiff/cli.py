# -*- coding: utf-8 -*-
"""SymplDiff Command Line Interface (CLI): Zero-Shot Clinical Registration."""

import argparse
import sys
from .api import register


def main():
    parser = argparse.ArgumentParser(
        prog="sympldiff-register",
        description="Universal Zero-Shot Diffeomorphic 3D MRI Registration with Exact Zero-Folding Guarantee (det(J) > 0)."
    )
    parser.add_argument(
        "moving",
        type=str,
        help="Path to Moving 3D MRI volume (e.g. moving.nii.gz)"
    )
    parser.add_argument(
        "fixed",
        type=str,
        help="Path to Fixed 3D MRI volume (e.g. fixed.nii.gz)"
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=None,
        help="Output path for the warped volume (e.g. warped.nii.gz)"
    )
    parser.add_argument(
        "--field",
        type=str,
        default=None,
        help="Output path for the continuous deformation field (e.g. deformation_field.nii.gz)"
    )
    parser.add_argument(
        "--moving-seg",
        type=str,
        default=None,
        help="Optional path to Moving segmentation mask to propagate with nearest-neighbor"
    )
    parser.add_argument(
        "--output-seg",
        type=str,
        default=None,
        help="Output path for propagated segmentation mask (.nii.gz)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="symplnet-brain",
        help="Pretrained model identifier or path to .pt checkpoint"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cuda", "cpu"],
        help="Compute device (defaults to CUDA if available, else CPU)"
    )
    parser.add_argument(
        "--shape",
        nargs=3,
        type=int,
        default=[128, 128, 128],
        help="Canonical neural backbone processing resolution (D H W)"
    )
    parser.add_argument(
        "--skull-strip",
        type=str,
        default="auto",
        choices=["auto", "always", "never"],
        help="Cranial extraction mode before neural registration (default: auto)"
    )
    parser.add_argument(
        "--prealign",
        type=str,
        default="rigid",
        choices=["rigid", "translation", "none"],
        help="Initial spatial alignment before Lie diffeomorphism (default: rigid)"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default=None,
        choices=["fast", "accurate"],
        help="Registration preset ('fast'=instant zero-shot, 'accurate'=15-step Lie refinement)"
    )
    parser.add_argument(
        "--refine-steps",
        type=int,
        default=0,
        help="Optional test-time Lie-algebraic optimization steps (default: 0 = instant zero-shot)"
    )
    parser.add_argument(
        "--no-native-space",
        action="store_true",
        help="Keep output in canonical backbone shape instead of mapping back to fixed native space"
    )
    parser.add_argument(
        "--no-auto-center",
        action="store_true",
        help="Disable automatic initial spatial pre-alignment"
    )

    args = parser.parse_args()
    strip_map = {"auto": "auto", "always": True, "never": False}

    print("=================================================================")
    print("SYMPLDIFF: UNIVERSAL CLINICAL 3D DIFFEOMORPHIC REGISTRATION ENGINE")
    print(f"Moving Scan: {args.moving}")
    print(f"Fixed Scan:  {args.fixed}")
    print(f"Model:       {args.model}")
    print("=================================================================")

    try:
        register(
            moving=args.moving,
            fixed=args.fixed,
            model=args.model,
            device=args.device,
            target_shape=tuple(args.shape),
            auto_center=not args.no_auto_center,
            prealign=args.prealign,
            apply_skull_strip=strip_map[args.skull_strip],
            return_native_space=not args.no_native_space,
            refine_steps=args.refine_steps,
            mode=args.mode,
            moving_seg=args.moving_seg,
            output_seg_path=args.output_seg,
            output_path=args.output,
            field_path=args.field,
        )
        print("[SUCCESS] Registration completed with exact topological invertibility guarantee.")
        sys.exit(0)
    except Exception as e:
        print(f"[ERROR] Registration failed: {e}", file=sys.stderr)
        sys.exit(1)


def dispatch_main():
    """Subcommand dispatcher supporting both `sympldiff register ...` and `sympldiff ...`."""
    if len(sys.argv) > 1 and sys.argv[1] == "register":
        sys.argv = [f"{sys.argv[0]} register"] + sys.argv[2:]
    main()


if __name__ == "__main__":
    dispatch_main()
