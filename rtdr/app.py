from __future__ import annotations

import argparse

import gradio as gr

from rtdr.pipeline import RealtimePipeline


def build_demo() -> gr.Blocks:
    pipeline = RealtimePipeline()

    with gr.Blocks(title="RealTimeDepthRelight") as demo:
        gr.Markdown(
            """
            # RealTimeDepthRelight

            Browser webcam → remote DINOv2 depth → depth-guided relighting.

            For remote camera access, use HTTPS/Gradio share or SSH port-forward to `localhost`;
            many browsers block webcam access from plain remote HTTP origins.
            """
        )

        with gr.Row():
            camera = gr.Image(
                label="Camera",
                sources=["webcam"],
                streaming=True,
                type="numpy",
                image_mode="RGB",
                width=448,
                height=336,
                webcam_options=gr.WebcamOptions(
                    mirror=True,
                    constraints={"video": {"width": 448, "height": 336, "frameRate": 30}},
                ),
            )
            relit = gr.Image(label="Relighting preview", type="numpy", image_mode="RGB")

        with gr.Row():
            brightness = gr.Slider(0.0, 30.0, value=8.0, step=0.25, label="Light brightness")
            light_radius = gr.Slider(0.12, 0.9, value=0.45, step=0.02, label="Light radius / area")
            enable_hand = gr.Checkbox(value=True, label="Hand controls light")

        with gr.Accordion("Developer controls", open=False):
            with gr.Row():
                manual_x = gr.Slider(0.0, 1.0, value=0.72, step=0.01, label="Fallback light X")
                manual_y = gr.Slider(0.0, 1.0, value=0.52, step=0.01, label="Fallback light Y")
            with gr.Row():
                enable_dinov2 = gr.Checkbox(value=True, label="Use DINOv2 depth")
                depth_every_n = gr.Slider(1, 8, value=3, step=1, label="Depth update every N frames")

        status = gr.Textbox(label="Status", lines=3)

        with gr.Accordion("Debug depth snapshot", open=False):
            depth = gr.Image(label="Cached/latest DINOv2 depth", type="numpy", image_mode="RGB")
            depth_status = gr.Textbox(label="Debug status", lines=1)
            depth_button = gr.Button("Update depth snapshot")

        camera.stream(
            fn=pipeline.process_frame_preview_curated,
            inputs=[
                camera,
                brightness,
                light_radius,
                manual_x,
                manual_y,
                enable_dinov2,
                enable_hand,
                depth_every_n,
            ],
            outputs=[relit, status],
            stream_every=0.08,
            trigger_mode="always_last",
            queue=False,
        )
        depth_button.click(
            fn=pipeline.debug_depth,
            inputs=[camera, enable_dinov2],
            outputs=[depth, depth_status],
            queue=False,
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    demo = build_demo()
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
