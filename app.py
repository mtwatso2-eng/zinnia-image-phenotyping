from shiny import App, ui, render, reactive
import numpy as np
import matplotlib.pyplot as plt
import cv2
from pathlib import Path
import os
import time
import pandas as pd
import tensorflow as tf
from scipy import signal
from PIL import Image, ImageOps
from tensorflow.keras.optimizers import RMSprop
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import base64
import asyncio
import zipfile
from io import BytesIO
import utils
import zinnia_image_analysis

app_ui = ui.page_fluid(
    ui.h2("Zinnia Image Phenotyping"),
    ui.tags.script(utils.fileIterator),
    ui.tags.script(utils.colorCorrectIterator),
    ui.navset_tab(
        ui.nav_panel(
            "Phenotyping",
            ui.input_action_button("select_dir", "Select Directory", onclick="selectDirectory()"),
            ui.br(), ui.output_ui("image_display"), ui.br(),
            ui.download_button("downloadResults", "Download Phenotypes CSV"),
            ui.output_data_frame("phenotype_table"),
            ui.output_ui("completion_message"),
            ui.output_ui("processing_done"),  # Hidden output for JS signaling
        ),
        ui.nav_panel(
            "Color Correction",
            ui.p("Select a folder of images to color correct. Each image is corrected against the reference image and can be downloaded as a .zip."),
            ui.input_action_button("select_cc_dir", "Select Directory", onclick="selectCCDirectory()"),
            ui.br(), ui.output_ui("cc_progress"), ui.br(),
            ui.output_ui("cc_preview"), ui.br(),
            ui.download_button("downloadCorrected", "Download Color Corrected Images (.zip)"),
            ui.output_data_frame("cc_table"),
        ),
    ),
)

def server(input, output, session):
    # Reactive values for storing data
    phenotypes = reactive.value(pd.DataFrame(columns=["imageName", "diameter", "meanColorR", "meanColorG", "meanColorB", "stemLength"]))
    processed_image = reactive.value(None)
    processing_done_counter = reactive.value(0)  # Counter for signaling

    @reactive.effect
    def keep_alive():
        # This will trigger every 5 seconds
        reactive.invalidate_later(5)
        print("Keeping session alive...")
    
    @reactive.effect
    async def process_current_image():
        if not input.current_image():
            processed_image.set(None)
            return
        
        current_index = input.current_index() + 1
        total_images = input.total_images()
        
        with ui.Progress(min=1, max=total_images) as p:
            p.set(current_index, 
                  message=f"Processing image {current_index} of {total_images}",
                  detail="Analyzing image for phenotypes...")
            
            # Convert base64 to image
            print("loading image")
            image_data = base64.b64decode(input.current_image())
            nparr = np.frombuffer(image_data, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            # Process image with phenotype analyzer
            try:
                img, phenotypes_df = zinnia_image_analysis.countImage(img, input.current_image_name())
                img = cv2.resize(img, (0,0), fx=0.25, fy=0.25)
                print(f"Processed image: {input.current_image_name()}, found {len(phenotypes_df)} phenotypes")
            except Exception as e:
                print(f"Error processing image {input.current_image_name()}: {str(e)}")
                img = cv2.resize(img, (0,0), fx=0.25, fy=0.25)
                phenotypes_df = pd.DataFrame(columns=["imageName", "diameter", "meanColorR", "meanColorG", "meanColorB", "stemLength"])

            with reactive.isolate():
                if not phenotypes_df.empty:
                    phenotypes.set(pd.concat([phenotypes.get(), phenotypes_df]))
                    print(f"Total phenotypes accumulated: {len(phenotypes.get())}")

            # Create figure for this image
            fig = plt.figure(figsize=(10, 8))
            plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            plt.axis('off')
            plt.title(input.current_image_name())
            
            # Convert figure to base64
            buf = BytesIO()
            fig.savefig(buf, format='png', bbox_inches='tight')
            plt.close(fig)
            buf.seek(0)
            img_str = base64.b64encode(buf.getvalue()).decode()
            
            processed_image.set(img_str)
            # Signal to frontend that processing is done
            with reactive.isolate():
                processing_done_counter.set(processing_done_counter.get() + 1)

    @output
    @render.ui
    def image_display():
        if processed_image.get() is None:
            return ui.p("Select a directory with images to begin analysis")
        return ui.img(src=f"data:image/png;base64,{processed_image.get()}")
    
    @output
    @render.data_frame
    def phenotype_table():
        phenotypes_df = phenotypes.get()
        if phenotypes_df.empty:
            return pd.DataFrame(columns=["imageName", "diameter", "meanColorR", "meanColorG", "meanColorB", "stemLength"])
        
        return phenotypes_df

    @output
    @render.ui
    def completion_message():
        if input.show_completion():
            return ui.div(
                ui.h3("Processing Complete!", style="color: green;"),
                ui.p("All images have been processed."),
                style="margin: 20px 0; padding: 20px; background-color: #f0f0f0; border-radius: 5px;"
            )
        return None
    
    @output
    @render.ui
    def processing_done():
        # Hidden div for JS to observe
        return ui.div(str(processing_done_counter.get()), id="processing_done", style="display:none;")

    @render.download(filename="phenotypes.csv")
    async def downloadResults():
        await asyncio.sleep(0.25)
        yield phenotypes.get().to_csv(index=False)

    # ---- Color Correction tab ----
    cc_results = reactive.value({})  # output filename -> PNG bytes (successful corrections only)
    cc_status = reactive.value(pd.DataFrame(columns=["imageName", "status", "detail"]))
    cc_total = reactive.value(0)
    cc_latest = reactive.value(None)  # dict with base64 previews of the most recent image

    def _thumbnail_b64(img):
        small = cv2.resize(img, (0, 0), fx=0.25, fy=0.25)
        ok, buf = cv2.imencode(".jpg", small)
        return base64.b64encode(buf.tobytes()).decode()

    @reactive.effect
    @reactive.event(input.cc_start)
    async def cc_start_handler():
        # New folder selected: clear previous results and request the first image
        cc_results.set({})
        cc_status.set(pd.DataFrame(columns=["imageName", "status", "detail"]))
        cc_latest.set(None)
        cc_total.set(int(input.cc_start()))
        await session.send_custom_message("cc_next", {"index": 0})

    @reactive.effect
    @reactive.event(input.cc_image)
    async def cc_image_handler():
        payload = input.cc_image()
        index = int(payload["index"])
        name = payload["name"]
        with reactive.isolate():
            total = cc_total.get()  # isolate so this effect doesn't re-run when the total changes

        status, detail = "corrected", ""
        try:
            img = cv2.imdecode(np.frombuffer(base64.b64decode(payload["data"]), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("could not decode image")
            corrected = zinnia_image_analysis.colorCorrect(img)
            ok, png_buf = cv2.imencode(".png", corrected)
            out_name = f"{Path(name).stem}_color_corrected.png"
            with reactive.isolate():
                results = dict(cc_results.get())
                results[out_name] = png_buf.tobytes()
                cc_results.set(results)
            with reactive.isolate():
                cc_latest.set({
                    "name": name,
                    "original": _thumbnail_b64(img),
                    "corrected": _thumbnail_b64(corrected),
                })
        except Exception as e:
            status, detail = "failed", str(e)
            print(f"Color correction failed for {name}: {e}")

        with reactive.isolate():
            status_df = pd.concat([cc_status.get(), pd.DataFrame([{"imageName": name, "status": status, "detail": detail}])], ignore_index=True)
            cc_status.set(status_df)

        if index + 1 < total:
            await session.send_custom_message("cc_next", {"index": index + 1})

    @output
    @render.ui
    def cc_progress():
        total = cc_total.get()
        if total == 0:
            return ui.p("No folder selected yet.")
        status_df = cc_status.get()
        corrected = int((status_df["status"] == "corrected").sum())
        failed = int((status_df["status"] == "failed").sum())
        return ui.p(f"Processed {len(status_df)} of {total} images: {corrected} corrected, {failed} failed.")

    @output
    @render.ui
    def cc_preview():
        latest = cc_latest.get()
        if latest is None:
            return None
        return ui.div(
            ui.p(f"Most recent: {latest['name']}"),
            ui.div(
                ui.div(ui.p("Original"), ui.img(src=f"data:image/jpeg;base64,{latest['original']}")),
                ui.div(ui.p("Color corrected"), ui.img(src=f"data:image/jpeg;base64,{latest['corrected']}")),
                style="display:flex; gap:16px;",
            ),
        )

    @output
    @render.data_frame
    def cc_table():
        return cc_status.get()

    @render.download(filename="color_corrected_images.zip")
    async def downloadCorrected():
        await asyncio.sleep(0.25)
        buf = BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for out_name, png_bytes in cc_results.get().items():
                zf.writestr(out_name, png_bytes)
        yield buf.getvalue()

app = App(app_ui, server)
