#!/usr/bin/env python3
"""Project real images into the StyleGAN2 latent space.

Plain-Python counterpart of the Colab notebooks in this repository:
-   stylegan2_projecting_images.ipynb (single image, original StyleGAN2),
-   stylegan2_projecting_images_with_my_fork.ipynb (batch, W(1,*) or W(18,*)).

The script pre-processes input images (center-crop or FFHQ-style face
alignment) and then shells out to the StyleGAN2 projector
(``run_projector.py`` from NVlabs/stylegan2 or ``project_images.py`` from
the tiled-projector fork).

Heavy dependencies (Pillow, dlib, TensorFlow) are imported lazily so that
``--help`` and the test-suite run without them.

Example:
    python project_images.py emmanuel-macron.jpg -o results/ \
        --method align --stylegan2-dir ./stylegan2 \
        --network stylegan2-ffhq-config-f.pkl --num-steps 1000
"""

import argparse
import glob
import os
import subprocess
import sys

DEFAULT_NETWORK_URL = (
    "http://d36zk2xti64re0.cloudfront.net/stylegan2/networks/"
    "stylegan2-ffhq-config-f.pkl"
)
SHAPE_PREDICTOR_URL = (
    "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
)


def center_crop(image_path, output_path, size=1024):
    """Center-crop to ``size`` x ``size`` (ImageMagick ``-resize WxH^ -extent``)."""
    from PIL import Image

    with Image.open(image_path) as img:
        img = img.convert("RGB")
        w, h = img.size
        scale = size / min(w, h)
        new_size = (max(size, round(w * scale)), max(size, round(h * scale)))
        img = img.resize(new_size, Image.LANCZOS)
        left = (new_size[0] - size) // 2
        top = (new_size[1] - size) // 2
        img = img.crop((left, top, left + size, top + size))
        img.save(output_path)
    return output_path


def align_face(image_path, output_path, predictor_path, size=1024):
    """FFHQ-style alignment based on 68 dlib face landmarks."""
    import dlib
    from PIL import Image

    img = dlib.load_rgb_image(image_path)
    detector = dlib.get_frontal_face_detector()
    shape_predictor = dlib.shape_predictor(predictor_path)

    dets = detector(img, 1)
    if not dets:
        raise ValueError("No face detected in {}".format(image_path))

    shape = shape_predictor(img, dets[0])
    chips = dlib.get_face_chips(img, [shape], size=size)
    Image.fromarray(chips[0]).save(output_path)
    return output_path


def prepare_inputs(input_path, work_dir, method="crop", predictor_path=None,
                   size=1024):
    """Pre-process one image or a folder of images into ``work_dir`` as PNG."""
    os.makedirs(work_dir, exist_ok=True)

    if os.path.isdir(input_path):
        image_paths = sorted(
            p for p in glob.glob(os.path.join(input_path, "*"))
            if p.lower().endswith((".png", ".jpg", ".jpeg"))
        )
    else:
        image_paths = [input_path]

    if not image_paths:
        raise ValueError("No input images found in {}".format(input_path))

    prepared = []
    for image_path in image_paths:
        base = os.path.splitext(os.path.basename(image_path))[0]
        output_path = os.path.join(work_dir, base + ".png")
        if method == "align":
            if predictor_path is None:
                raise ValueError(
                    "--predictor is required with --method align "
                    "(download: {})".format(SHAPE_PREDICTOR_URL)
                )
            align_face(image_path, output_path, predictor_path, size=size)
        else:
            center_crop(image_path, output_path, size=size)
        prepared.append(output_path)
        print("Prepared {}".format(output_path))
    return prepared


def run_projection(input_dir, output_dir, stylegan2_dir, network,
                   num_steps=1000, no_tiled=False, video=False, video_mode=2):
    """Run the StyleGAN2 projector on a folder of pre-processed images."""
    os.makedirs(output_dir, exist_ok=True)

    projector = os.path.join(stylegan2_dir, "project_images.py")
    if os.path.isfile(projector):
        # Fork (woctezuma/stylegan2, branch tiled-projector): batch projection.
        cmd = [sys.executable, projector, input_dir, output_dir,
               "--network", network, "--num-steps", str(num_steps)]
        if no_tiled:
            cmd.append("--no-tiled")
        if video:
            cmd += ["--video", "True", "--video-mode", str(video_mode)]
    else:
        # Original (NVlabs/stylegan2): run_projector.py project-real-images.
        projector = os.path.join(stylegan2_dir, "run_projector.py")
        if not os.path.isfile(projector):
            raise FileNotFoundError(
                "No projector found in {} (expected project_images.py or "
                "run_projector.py)".format(stylegan2_dir)
            )
        cmd = [sys.executable, projector, "project-real-images",
               "--data-dir", os.path.dirname(os.path.normpath(input_dir)),
               "--dataset", "real",
               "--network", network,
               "--num-steps", str(num_steps)]

    print("Running: {}".format(" ".join(cmd)))
    subprocess.check_call(cmd, cwd=stylegan2_dir)
    return output_dir


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input",
                        help="Input image file or folder of images")
    parser.add_argument("-o", "--output", default="results/projected",
                        help="Output folder for projections "
                             "(default: %(default)s)")
    parser.add_argument("--work-dir", default="datasets/aligned_images",
                        help="Folder for pre-processed images "
                             "(default: %(default)s)")
    parser.add_argument("--method", choices=["crop", "align"], default="crop",
                        help="Pre-processing: center-crop or FFHQ alignment "
                             "(default: %(default)s)")
    parser.add_argument("--predictor", default="shape_predictor_68_face_landmarks.dat",
                        help="Path to dlib shape predictor (used with "
                             "--method align)")
    parser.add_argument("--size", type=int, default=1024,
                        help="Output resolution (default: %(default)s)")
    parser.add_argument("--stylegan2-dir", default="stylegan2",
                        help="Path to a clone of StyleGAN2 (default: %(default)s)")
    parser.add_argument("--network", default=DEFAULT_NETWORK_URL,
                        help="Pretrained network .pkl or URL (default: FFHQ "
                             "config-f)")
    parser.add_argument("--num-steps", type=int, default=1000,
                        help="Projection steps (default: %(default)s)")
    parser.add_argument("--no-tiled", action="store_true",
                        help="Use extended projection W(18,*) instead of W(1,*) "
                             "(fork only)")
    parser.add_argument("--video", action="store_true",
                        help="Also render a projection video (fork only)")
    parser.add_argument("--video-mode", type=int, default=2,
                        help="Video mode for the fork projector "
                             "(default: %(default)s)")
    parser.add_argument("--skip-preprocessing", action="store_true",
                        help="Assume --work-dir already contains aligned PNGs")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    if not args.skip_preprocessing:
        prepare_inputs(args.input, args.work_dir, method=args.method,
                       predictor_path=args.predictor, size=args.size)

    run_projection(args.work_dir, args.output, args.stylegan2_dir,
                   args.network, num_steps=args.num_steps,
                   no_tiled=args.no_tiled, video=args.video,
                   video_mode=args.video_mode)
    print("Done. Results in {}".format(args.output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
