import streamlit as st
import logging
import pandas as pd
import requests
import json
import re
import random
import time
import unicodedata
from typing import Optional, Dict, Any, Tuple, List
import vertexai
from vertexai.generative_models import GenerativeModel, Part
from tenacity import retry, stop_after_attempt, wait_fixed
import os
from pathlib import Path
import replicate
import base64
import threading
import zipfile
import io
import sys
import websocket
import uuid
from PIL import Image

# API Configuration - Update these with your actual keys
REPLICATE_API_TOKEN = "r8_W83HFMPJxNG7XesH0J4PquNQffOjcaB06MCly"
PROJECT_ID = "glanceai-sandbox-8372"
LOCATION = "us-central1"
MODEL_NAME = "gemini-2.5-flash"
SERVICE_ACCOUNT_FILE = "glanceai-sandbox-8372-729b31a038c3.json"

# ComfyUI Configuration
COMFYUI_SERVER_ADDRESS = "34.142.205.152"
COMFYUI_BASE_PATH = "/comfy"  # Path prefix for ComfyUI

# Set environment variables
os.environ["REPLICATE_API_TOKEN"] = REPLICATE_API_TOKEN

# Setup logging for terminal
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Rate limiting class
class RateLimiter:
    def __init__(self, max_requests_per_minute=500):
        self.max_requests = max_requests_per_minute
        self.requests = []
        self.lock = threading.Lock()
    
    def wait_if_needed(self):
        with self.lock:
            now = time.time()
            self.requests = [req_time for req_time in self.requests if now - req_time < 60]
            
            if len(self.requests) >= self.max_requests:
                sleep_time = 61 - (now - self.requests[0])
                if sleep_time > 0:
                    logger.info(f"Rate limit reached, waiting {sleep_time:.1f} seconds...")
                    time.sleep(sleep_time)
                    now = time.time()
                    self.requests = [req_time for req_time in self.requests if now - req_time < 60]
            
            self.requests.append(now)

class ComfyUIClient:
    def __init__(self, server_address: str):
        self.server_address = server_address
        self.client_id = str(uuid.uuid4())
        self.session = requests.Session()  # Add session for efficiency
        
    def upload_image(self, local_image_path: str, server_filename: str) -> bool:
        """Upload image to ComfyUI server"""
        try:
            with open(local_image_path, 'rb') as f:
                files = {'image': (server_filename, f, 'image/png')}
                response = self.session.post(f"http://{self.server_address}{COMFYUI_BASE_PATH}/upload/image", files=files)
                
                if response.status_code == 200:
                    logger.info(f"✅ Uploaded {server_filename} to ComfyUI")
                    return True
                else:
                    logger.error(f"❌ Upload failed: HTTP {response.status_code}")
                    return False
        except Exception as e:
            logger.error(f"Error uploading {local_image_path}: {e}")
            return False
        
    def queue_prompt(self, prompt):
        """Queue a prompt for execution on ComfyUI server"""
        p = {"prompt": prompt, "client_id": self.client_id}
        data = json.dumps(p).encode('utf-8')
        req = requests.post(f"http://{self.server_address}{COMFYUI_BASE_PATH}/prompt", data=data, 
                           headers={'Content-Type': 'application/json'})
        return json.loads(req.text)
    
    def get_image(self, filename, subfolder, folder_type):
        """Retrieve generated image from ComfyUI server"""
        data = {"filename": filename, "subfolder": subfolder, "type": folder_type}
        url_values = '&'.join([f"{k}={v}" for k, v in data.items()])
        response = requests.get(f"http://{self.server_address}{COMFYUI_BASE_PATH}/view?{url_values}")
        return response.content
    
    def get_history(self, prompt_id):
        """Get execution history for a prompt"""
        response = requests.get(f"http://{self.server_address}{COMFYUI_BASE_PATH}/history/{prompt_id}")
        return json.loads(response.text)
    
    def wait_for_completion(self, prompt_id, callback=None):
        """Wait for prompt execution to complete with optional progress callback"""
        max_wait = 300  # 5 minutes timeout
        start_time = time.time()
        
        while time.time() - start_time < max_wait:
            history = self.get_history(prompt_id)
            if prompt_id in history:
                if callback:
                    callback("Face swap processing...")
                return history[prompt_id]
            
            if callback:
                callback("Waiting for face swap to complete...")
            time.sleep(2)
        
        raise TimeoutError("ComfyUI processing timed out")

class FaceSwapProcessor:
    def __init__(self, comfyui_client: ComfyUIClient):
        self.client = comfyui_client
        self.base_workflow = self.load_face_swap_workflow()
    
    def load_face_swap_workflow(self):
        """Load the face swap workflow JSON template"""
        workflow = {
            "322": {
                "inputs": {
                    "samples": ["326", 0],
                    "vae": ["331", 2]
                },
                "class_type": "VAEDecode",
                "_meta": {"title": "VAE Decode"}
            },
            "323": {
                "inputs": {
                    "weight": 0.8,
                    "start_at": 0,
                    "end_at": 1,
                    "instantid": ["333", 0],
                    "insightface": ["334", 0],
                    "control_net": ["335", 0],
                    "image": ["329", 0],
                    "model": ["331", 0],
                    "positive": ["337", 0],
                    "negative": ["336", 0],
                    "image_kps": ["376", 0]
                },
                "class_type": "ApplyInstantID",
                "_meta": {"title": "Apply InstantID"}
            },
            "324": {
                "inputs": {
                    "strength": 0.8,
                    "start_percent": 0,
                    "end_percent": 1,
                    "positive": ["323", 1],
                    "negative": ["323", 2],
                    "control_net": ["338", 0],
                    "image": ["339", 0]
                },
                "class_type": "ControlNetApplyAdvanced",
                "_meta": {"title": "Apply ControlNet"}
            },
            "326": {
                "inputs": {
                    "seed": random.randint(1, 2**32),
                    "steps": 5,
                    "cfg": 2,
                    "sampler_name": "dpmpp_sde",
                    "scheduler": "karras",
                    "denoise": 1,
                    "model": ["323", 0],
                    "positive": ["324", 0],
                    "negative": ["324", 1],
                    "latent_image": ["352", 0]
                },
                "class_type": "KSampler",
                "_meta": {"title": "KSampler"}
            },
            "328": {
                "inputs": {
                    "enabled": True,
                    "swap_model": "inswapper_128_fp16.onnx",
                    "facedetection": "retinaface_resnet50",
                    "face_restore_model": "none",
                    "face_restore_visibility": 0.5,
                    "codeformer_weight": 1,
                    "input_image": ["322", 0],
                    "source_image": ["329", 0],
                    "options": ["342", 0]
                },
                "class_type": "ReActorFaceSwapOpt",
                "_meta": {"title": "ReActor 🌌 Fast Face Swap [OPTIONS]"}
            },
            "329": {
                "inputs": {
                    "image": "id.jpg"
                },
                "class_type": "LoadImage",
                "_meta": {"title": "Selfie"}
            },
            "331": {
                "inputs": {
                    "ckpt_name": "realvisxlV40.oFmv.safetensors"
                },
                "class_type": "CheckpointLoaderSimple",
                "_meta": {"title": "Load Checkpoint"}
            },
            "333": {
                "inputs": {
                    "instantid_file": "ip-adapter.bin"
                },
                "class_type": "InstantIDModelLoader",
                "_meta": {"title": "Load InstantID Model"}
            },
            "334": {
                "inputs": {
                    "provider": "CUDA"
                },
                "class_type": "InstantIDFaceAnalysis",
                "_meta": {"title": "InstantID Face Analysis"}
            },
            "335": {
                "inputs": {
                    "control_net_name": "diffusion_pytorch_model.safetensors"
                },
                "class_type": "ControlNetLoader",
                "_meta": {"title": "Load ControlNet Model"}
            },
            "336": {
                "inputs": {
                    "text": "(octane render, render, drawing, anime, bad photo, bad photography:1.3), (worst quality, low quality, blurry:1.2), (bad teeth, deformed teeth, deformed lips), (bad anatomy, bad proportions:1.1), (deformed iris, deformed pupils), (deformed eyes, bad eyes), (deformed face, ugly face, bad face), (deformed hands, bad hands, fused fingers), morbid, mutilated, mutation, disfigured",
                    "clip": ["331", 1]
                },
                "class_type": "CLIPTextEncode",
                "_meta": {"title": "CLIP Text Encode (Prompt)"}
            },
            "337": {
                "inputs": {
                    "text": "",
                    "clip": ["331", 1]
                },
                "class_type": "CLIPTextEncode",
                "_meta": {"title": "CLIP Text Encode (Prompt)"}
            },
            "338": {
                "inputs": {
                    "control_net_name": "diffusion_depth_pytorch_model.fp16.safetensors"
                },
                "class_type": "ControlNetLoader",
                "_meta": {"title": "Load ControlNet Model"}
            },
            "339": {
                "inputs": {
                    "a": 6.28,
                    "bg_threshold": 0.1,
                    "resolution": 1024,
                    "image": ["376", 0]
                },
                "class_type": "MiDaS-DepthMapPreprocessor",
                "_meta": {"title": "MiDaS Depth Map"}
            },
            "342": {
                "inputs": {
                    "input_faces_order": "left-right",
                    "input_faces_index": "0",
                    "detect_gender_input": "no",
                    "source_faces_order": "left-right",
                    "source_faces_index": "0",
                    "detect_gender_source": "no",
                    "console_log_level": 1
                },
                "class_type": "ReActorOptions",
                "_meta": {"title": "ReActor 🌌 Options"}
            },
            "352": {
                "inputs": {
                    "samples": ["353", 0],
                    "mask": ["401", 0]
                },
                "class_type": "SetLatentNoiseMask",
                "_meta": {"title": "Set Latent Noise Mask"}
            },
            "353": {
                "inputs": {
                    "pixels": ["376", 0],
                    "vae": ["331", 2]
                },
                "class_type": "VAEEncode",
                "_meta": {"title": "VAE Encode"}
            },
            "361": {
                "inputs": {
                    "color_space": "RGB",
                    "factor": 1,
                    "device": "auto",
                    "batch_size": 0,
                    "image": ["328", 0],
                    "reference": ["373", 0]
                },
                "class_type": "ImageColorMatch+",
                "_meta": {"title": "🔧 Image Color Match"}
            },
            "362": {
                "inputs": {
                    "facedetection": "retinaface_resnet50",
                    "model": "codeformer-v0.1.0.pth",
                    "visibility": 0.5,
                    "codeformer_weight": 1,
                    "image": ["361", 0]
                },
                "class_type": "ReActorRestoreFace",
                "_meta": {"title": "Restore Face 🌌 ReActor"}
            },
            "363": {
                "inputs": {
                    "filename_prefix": "ComfyUI",
                    "images": ["362", 0]
                },
                "class_type": "SaveImage",
                "_meta": {"title": "Save Image"}
            },
            "372": {
                "inputs": {
                    "image": "reference_image.png"
                },
                "class_type": "LoadImage",
                "_meta": {"title": "PRI"}
            },
            "373": {
                "inputs": {
                    "image": "reference_image.png"
                },
                "class_type": "LoadImage",
                "_meta": {"title": "Reference Image"}
            },
            "374": {
                "inputs": {
                    "method": "human_parsing_lip",
                    "confidence": 0.4,
                    "crop_multi": 0,
                    "mask_components": "2,13",
                    "image": ["372", 0]
                },
                "class_type": "easy humanSegmentation",
                "_meta": {"title": "Human Segmentation"}
            },
            "376": {
                "inputs": {
                    "blend_percentage": 1,
                    "image_a": ["372", 0],
                    "image_b": ["373", 0],
                    "mask": ["397", 0]
                },
                "class_type": "Image Blend by Mask",
                "_meta": {"title": "Image Blend by Mask"}
            },
            "380": {
                "inputs": {
                    "dilation": 10,
                    "mask": ["374", 1]
                },
                "class_type": "ImpactDilateMask",
                "_meta": {"title": "Dilate Mask"}
            },
            "388": {
                "inputs": {
                    "method": "human_parsing_lip",
                    "confidence": 0.4,
                    "crop_multi": 0,
                    "mask_components": "14,15,17,16",
                    "image": ["373", 0]
                },
                "class_type": "easy humanSegmentation",
                "_meta": {"title": "Human Segmentation"}
            },
            "390": {
                "inputs": {
                    "dilation": 2,
                    "mask": ["388", 1]
                },
                "class_type": "ImpactDilateMask",
                "_meta": {"title": "Dilate Mask"}
            },
            "393": {
                "inputs": {
                    "mask_a": ["380", 0],
                    "mask_b": ["408", 0]
                },
                "class_type": "Masks Combine Regions",
                "_meta": {"title": "Masks Combine Regions"}
            },
            "396": {
                "inputs": {
                    "mask": ["393", 0]
                },
                "class_type": "InvertMask",
                "_meta": {"title": "InvertMask"}
            },
            "397": {
                "inputs": {
                    "mask": ["396", 0]
                },
                "class_type": "MaskToImage",
                "_meta": {"title": "Convert Mask to Image"}
            },
            "399": {
                "inputs": {
                    "dilation": 50,
                    "mask": ["380", 0]
                },
                "class_type": "ImpactDilateMask",
                "_meta": {"title": "Dilate Mask"}
            },
            "400": {
                "inputs": {
                    "dilation": 40,
                    "mask": ["390", 0]
                },
                "class_type": "ImpactDilateMask",
                "_meta": {"title": "Dilate Mask"}
            },
            "401": {
                "inputs": {
                    "mask_a": ["399", 0],
                    "mask_b": ["400", 0],
                    "mask_c": ["410", 0],
                    "mask_d": ["414", 0]
                },
                "class_type": "Masks Combine Regions",
                "_meta": {"title": "Masks Combine Regions"}
            },
            "407": {
                "inputs": {
                    "method": "human_parts (deeplabv3p)",
                    "confidence": 0.4,
                    "crop_multi": 0,
                    "mask_components": "6",
                    "image": ["372", 0]
                },
                "class_type": "easy humanSegmentation",
                "_meta": {"title": "Human Segmentation"}
            },
            "408": {
                "inputs": {
                    "dilation": 0,
                    "mask": ["407", 1]
                },
                "class_type": "ImpactDilateMask",
                "_meta": {"title": "Dilate Mask"}
            },
            "410": {
                "inputs": {
                    "dilation": 40,
                    "mask": ["408", 0]
                },
                "class_type": "ImpactDilateMask",
                "_meta": {"title": "Dilate Mask"}
            },
            "411": {
                "inputs": {
                    "method": "human_parts (deeplabv3p)",
                    "confidence": 0.4,
                    "crop_multi": 0,
                    "mask_components": "6",
                    "image": ["373", 0]
                },
                "class_type": "easy humanSegmentation",
                "_meta": {"title": "Human Segmentation"}
            },
            "412": {
                "inputs": {
                    "dilation": 10,
                    "mask": ["411", 1]
                },
                "class_type": "ImpactDilateMask",
                "_meta": {"title": "Dilate Mask"}
            },
            "414": {
                "inputs": {
                    "dilation": 40,
                    "mask": ["412", 0]
                },
                "class_type": "ImpactDilateMask",
                "_meta": {"title": "Dilate Mask"}
            }
        }
        return workflow
    
    def process_face_swap(self, reference_image_path: str, selfie_image_path: str, 
                         output_filename: str, progress_callback=None) -> Optional[str]:
        """Process face swap using ComfyUI workflow with proper image upload"""
        try:
            if progress_callback:
                progress_callback("Uploading images to ComfyUI...")
            
            # Generate unique filenames to avoid conflicts
            unique_id = str(uuid.uuid4())[:8]
            reference_server_name = f"reference_{unique_id}.png"
            selfie_server_name = f"id_{unique_id}.jpg"
            
            # Upload reference image (PRI)
            if not self.client.upload_image(reference_image_path, reference_server_name):
                raise Exception("Failed to upload reference image")
            
            # Upload selfie (ID)
            if not self.client.upload_image(selfie_image_path, selfie_server_name):
                raise Exception("Failed to upload selfie image")
            
            # Update workflow with uploaded filenames
            workflow = self.base_workflow.copy()
            
            # Update image references to use uploaded files
            workflow["329"]["inputs"]["image"] = selfie_server_name  # Selfie (ID)
            workflow["372"]["inputs"]["image"] = reference_server_name  # PRI
            workflow["373"]["inputs"]["image"] = reference_server_name  # Reference
            
            # Update output filename
            workflow["363"]["inputs"]["filename_prefix"] = output_filename.replace('.png', '')
            
            if progress_callback:
                progress_callback("Submitting face swap workflow...")
            
            # Queue the workflow
            result = self.client.queue_prompt(workflow)
            prompt_id = result['prompt_id']
            
            if progress_callback:
                progress_callback("Face swap processing started...")
            
            # Wait for completion
            history = self.client.wait_for_completion(prompt_id, progress_callback)
            
            if progress_callback:
                progress_callback("Face swap completed, retrieving image...")
            
            # Extract output image information
            if '363' in history['outputs']:
                images = history['outputs']['363']['images']
                if images:
                    image_info = images[0]
                    # Download the processed image
                    image_data = self.client.get_image(
                        image_info['filename'], 
                        image_info['subfolder'], 
                        image_info['type']
                    )
                    
                    # Save the image locally
                    output_path = f"streamlit_images/faceswap/{output_filename}"
                    os.makedirs(os.path.dirname(output_path), exist_ok=True)
                    
                    with open(output_path, 'wb') as f:
                        f.write(image_data)
                    
                    if progress_callback:
                        progress_callback("Face swap image saved successfully!")
                    
                    return output_path
            
            logger.error("No output images found in ComfyUI result")
            return None
            
        except Exception as e:
            logger.error(f"Face swap processing failed: {e}")
            if progress_callback:
                progress_callback(f"Face swap failed: {str(e)}")
            return None

class KontextConfig:
    def __init__(self, gender: str, output_folder: str = "generated_images"):
        self.model = "black-forest-labs/flux-kontext-max"
        self.output_format = "png"
        self.output_folder = Path(output_folder)
        self.output_folder.mkdir(exist_ok=True)
        
        # Create subfolders for organization
        self.reference_folder = self.output_folder / "reference"
        self.faceswap_folder = self.output_folder / "faceswap"
        self.reference_folder.mkdir(exist_ok=True)
        self.faceswap_folder.mkdir(exist_ok=True)
        
        self.input_image = "mid.png" if gender.lower() == "male" else "lean.png"
        
        if not Path(self.input_image).exists():
            st.warning(f"⚠️ Warning: Input image {self.input_image} not found. Please ensure it exists.")
        
        self.api_params = {
            'aspect_ratio': 'match_input_image',
            'safety_tolerance': 2,
            'output_format': 'png',
            'output_quality': 80,
            'prompt_upsampling': False,
            'guidance_scale': 3.5,
            'num_inference_steps': 28,
            'strength': 0.8,
        }

class SimplifiedInputs:
    def __init__(self):
        self.gender = None
        self.location = None
        self.activity = None
        self.outfit = None
        self.image_link = None
        self.free_text = None

class InterpretedVectors:
    def __init__(self):
        self.age_generation = None
        self.scene_mood = None
        self.season = None
        self.hair_style = None
        self.weather_context = None
        self.pose_type = None
        self.color_palette = None

class VibeContext:
    def __init__(self):
        self.dominant_vibe = None
        self.vibe_source = None
        self.secondary_vibes = []
        self.context_description = None

class CandidScene:
    def __init__(self):
        self.scene_number = None
        self.situation = None
        self.pose_body_language = None
        self.expression = None
        self.composition = None
        self.outfit_context = None
        self.environmental_details = None
        self.lighting_mood = None
        self.scene_title = None

class EnhancedCandidSceneGenerator:
    def __init__(self, gender: str):
        self.gender = gender.lower()
        self.setup_vertex_ai()
        self.rate_limiter = RateLimiter(max_requests_per_minute=500)
        self.image_cache = {}
        
        # Initialize ComfyUI client for face swap
        self.comfyui_client = ComfyUIClient(COMFYUI_SERVER_ADDRESS)
        self.face_swap_processor = FaceSwapProcessor(self.comfyui_client)
    
    def setup_vertex_ai(self):
        try:
            os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = SERVICE_ACCOUNT_FILE
            vertexai.init(project=PROJECT_ID, location=LOCATION)
            self.model = GenerativeModel(MODEL_NAME)
            logger.info("✅ Vertex AI initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Vertex AI: {e}")
            raise e
    
    @retry(stop=stop_after_attempt(3), wait=wait_fixed(2))
    def call_gemini(self, prompt: str, image_data: Part = None) -> str:
        try:
            if image_data:
                response = self.model.generate_content([prompt, image_data])
            else:
                response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            logger.error(f"Gemini call failed: {e}")
            raise e
    
    def clean_and_sanitize_text(self, text: str) -> str:
        if not text:
            return ""
        
        text = unicodedata.normalize('NFKD', text)
        
        replacements = {
            '\u2019': "'", '\u2018': "'", '\u201c': '"', '\u201d': '"',
            '\u2013': '-', '\u2014': '-', '\u2026': '...', '\u00a0': ' ',
            '\u00ae': '(R)', '\u00a9': '(C)', '\u2122': '(TM)',
        }
        
        for unicode_char, ascii_char in replacements.items():
            text = text.replace(unicode_char, ascii_char)
        
        text = text.encode('ascii', 'ignore').decode('ascii')
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def sanitize_filename(self, filename: str) -> str:
        if not filename:
            return "unnamed"
        
        filename = self.clean_and_sanitize_text(filename)
        filename = re.sub(r'[^\w\-_.]', '_', filename)
        filename = re.sub(r'_+', '_', filename)
        filename = filename.strip('_')
        
        if not filename:
            filename = "scene"
        
        return filename.lower()
    
    def encode_image_to_data_url(self, image_path: str) -> str:
        if image_path in self.image_cache:
            return self.image_cache[image_path]
            
        try:
            with open(image_path, "rb") as image_file:
                encoded_string = base64.b64encode(image_file.read()).decode('utf-8')
                
            extension = Path(image_path).suffix.lower()
            mime_type_map = {
                '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
                '.png': 'image/png', '.webp': 'image/webp', '.bmp': 'image/bmp'
            }
            mime_type = mime_type_map.get(extension, 'image/jpeg')
            
            data_url = f"data:{mime_type};base64,{encoded_string}"
            self.image_cache[image_path] = data_url
            
            return data_url
        except Exception as e:
            logger.error(f"Error encoding image {image_path}: {e}")
            raise
    
    def download_image_sync(self, image_url: str, output_path: str) -> bool:
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = requests.get(image_url, timeout=90)
                response.raise_for_status()
                
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                
                with open(output_path, 'wb') as f:
                    f.write(response.content)
                
                logger.info(f"Downloaded image to: {output_path}")
                return True
                
            except Exception as e:
                logger.warning(f"Download attempt {attempt + 1} failed: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                else:
                    logger.error(f"Error downloading image from {image_url}: {e}")
                    
        return False
    
    def aggressive_ascii_clean(self, text: str) -> str:
        if not text:
            return ""
        
        text = self.clean_and_sanitize_text(text)
        
        text = text.replace(''', "'").replace(''', "'")
        text = text.replace('"', '"').replace('"', '"')
        text = text.replace('—', '-').replace('–', '-')
        text = text.replace('…', '...')
        text = text.replace(' ', ' ')
        
        ascii_chars = []
        for char in text:
            if ord(char) <= 127:
                ascii_chars.append(char)
            else:
                if char in "''":
                    ascii_chars.append("'")
                elif char in '""':
                    ascii_chars.append('"')
                elif char in '—–':
                    ascii_chars.append('-')
                else:
                    continue
        
        result = ''.join(ascii_chars)
        result = re.sub(r'\s+', ' ', result).strip()
        
        return result

    # ======================
    # VALIDATION METHODS (Keep existing validation logic)
    # ======================
    
    def fetch_image_as_base64(self, image_url: str) -> str:
        """Fetch image from URL and convert to base64 for Gemini validation"""
        try:
            response = requests.get(image_url, timeout=30)
            response.raise_for_status()
            
            encoded_string = base64.b64encode(response.content).decode('utf-8')
            return encoded_string
            
        except Exception as e:
            logger.error(f"Error fetching image from URL for validation: {e}")
            raise
    
    def create_validation_prompt(self) -> str:
        """Create structured validation prompt for Gemini with back pose detection"""
        gender_text = "male" if self.gender == "male" else "female"
        
        validation_prompt = f"""
        Analyze this generated image and check these specific criteria for a candid photography session:
        
        CRITICAL VALIDATION CRITERIA:
        
        1. GENDER-SPECIFIC HUMAN COUNT:
           - Expected: Exactly ONE {gender_text} person clearly in focus as the main subject
           - Count only the main subject in sharp focus
           - Ignore any people in background/out of focus/blurred
           - If main subject is {gender_text}: VALID
           - If main subject is opposite gender: INVALID
           - If multiple people in focus: INVALID
        
        2. FACE VISIBILITY AND ORIENTATION:
           - Front profile (facing camera directly): VALID
           - Side profile (clear profile view): VALID
           - Three-quarter view (angled but face visible): VALID
           - Back of head only: INVALID
           - Back pose/rear view: INVALID
           - Face completely obscured/hidden: INVALID
           - Face too blurred to see features: INVALID
           
        STRICT RULE: The person must NOT be facing away from camera. Back poses where only the back of head/body is visible are INVALID.
        
        3. FOCUS QUALITY:
           - Main subject must be in sharp focus
           - Face should be clearly visible and recognizable
           - Body should be clearly defined
        
        4. COMPOSITION QUALITY:
           - Subject should be the clear focal point
           - Natural, candid pose (not overly posed)
           - Appropriate framing
        
        IMPORTANT: Be strict with gender identification. Only validate as passed if you can clearly identify the main subject as {gender_text}.
        
        Respond in this exact JSON format (no other text):
        {{
            "main_subject_gender": "[male/female/unclear]",
            "human_count_in_focus": [number],
            "correct_gender": [true/false],
            "face_visible": [true/false],
            "face_orientation": "[front_profile/side_profile/three_quarter/back_view/not_visible]",
            "is_back_pose": [true/false],
            "main_subject_in_focus": [true/false],
            "composition_quality": "[excellent/good/fair/poor]",
            "validation_passed": [true/false],
            "confidence_score": [0.0-1.0],
            "failure_reasons": ["reason1", "reason2"],
            "detailed_analysis": "[brief description of what you see]"
        }}
        """
        
        return validation_prompt
    
    @retry(stop=stop_after_attempt(3), wait=wait_fixed(2))
    def validate_image_from_url(self, image_url: str) -> Dict:
        """Validate image directly from URL before downloading"""
        try:
            logger.info(f"🔍 Validating image from URL...")
            
            # Rate limit validation calls
            self.rate_limiter.wait_if_needed()
            
            # Fetch image as base64
            image_base64 = self.fetch_image_as_base64(image_url)
            
            # Create validation prompt
            validation_prompt = self.create_validation_prompt()
            
            # Create Part object for image
            image_part = Part.from_data(
                data=base64.b64decode(image_base64),
                mime_type="image/png"
            )
            
            # Call Gemini with image and prompt
            response = self.call_gemini(validation_prompt, image_part)
            clean_response = self.clean_and_sanitize_text(response)
            
            logger.info(f"Validation response: {clean_response[:200]}...")
            
            # Extract JSON from response
            validation_data = self.extract_json_from_validation_response(clean_response)
            
            if validation_data:
                # Determine overall validation status
                passed = self.determine_validation_status(validation_data)
                
                return {
                    'passed': passed,
                    'details': validation_data,
                    'reason': self.get_failure_reason(validation_data) if not passed else 'Validation passed'
                }
            else:
                logger.error("Failed to parse validation response")
                return {
                    'passed': False,
                    'details': {},
                    'reason': 'Failed to parse validation response'
                }
                
        except Exception as e:
            logger.error(f"Validation error: {e}")
            return {
                'passed': False,
                'details': {},
                'reason': f'Validation failed: {str(e)}'
            }
    
    def extract_json_from_validation_response(self, response: str) -> Optional[Dict]:
        """Extract JSON from Gemini validation response"""
        try:
            # Try direct JSON parse first
            return json.loads(response.strip())
        except json.JSONDecodeError:
            pass
        
        try:
            # Try to extract JSON from code blocks
            json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL)
            if json_match:
                json_text = self.clean_and_sanitize_text(json_match.group(1))
                return json.loads(json_text)
        except json.JSONDecodeError:
            pass
        
        try:
            # Try to find JSON object in response
            json_match = re.search(r'(\{.*\})', response, re.DOTALL)
            if json_match:
                json_text = self.clean_and_sanitize_text(json_match.group(1))
                return json.loads(json_text)
        except json.JSONDecodeError:
            pass
        
        logger.warning(f"Failed to extract JSON from validation response: {response[:200]}...")
        return None
    
    def determine_validation_status(self, validation_data: Dict) -> bool:
        """Determine if image passes all validation criteria including back pose check"""
        try:
            # Check all critical criteria
            correct_gender = validation_data.get('correct_gender', False)
            human_count_valid = validation_data.get('human_count_in_focus', 0) == 1
            face_visible = validation_data.get('face_visible', False)
            in_focus = validation_data.get('main_subject_in_focus', False)
            
            # Face orientation check
            face_orientation = validation_data.get('face_orientation', 'not_visible')
            valid_orientations = ['front_profile', 'side_profile', 'three_quarter']
            face_orientation_valid = face_orientation in valid_orientations
            
            # Back pose check
            is_back_pose = validation_data.get('is_back_pose', False)
            back_pose_check = not is_back_pose  # Must NOT be a back pose
            
            # All criteria must pass
            all_passed = (
                correct_gender and 
                human_count_valid and 
                face_visible and 
                face_orientation_valid and 
                back_pose_check and
                in_focus
            )
            
            return all_passed
            
        except Exception as e:
            logger.error(f"Error determining validation status: {e}")
            return False
    
    def get_failure_reason(self, validation_data: Dict) -> str:
        """Generate detailed failure reason including back pose detection"""
        reasons = []
        
        if not validation_data.get('correct_gender', False):
            expected_gender = "male" if self.gender == "male" else "female"
            actual_gender = validation_data.get('main_subject_gender', 'unclear')
            reasons.append(f"Expected {expected_gender}, detected {actual_gender}")
        
        if validation_data.get('human_count_in_focus', 0) != 1:
            count = validation_data.get('human_count_in_focus', 0)
            reasons.append(f"Expected 1 person in focus, found {count}")
        
        if not validation_data.get('face_visible', False):
            reasons.append("Face not clearly visible")
        
        face_orientation = validation_data.get('face_orientation', 'not_visible')
        if face_orientation not in ['front_profile', 'side_profile', 'three_quarter']:
            reasons.append(f"Invalid face orientation: {face_orientation}")
        
        if validation_data.get('is_back_pose', False):
            reasons.append("Back pose detected - face must be visible from front or side")
        
        if not validation_data.get('main_subject_in_focus', False):
            reasons.append("Main subject not in focus")
        
        return "; ".join(reasons) if reasons else "Unknown validation failure"

    # ======================
    # GENERATION WITH VALIDATION (Keep existing logic)
    # ======================

    def generate_and_validate_image(self, base_image_path: str, prompt: str, output_path: str) -> Dict:
        """Generate image, validate once, then download only if valid - NO RETRIES"""
        result = {
            'success': False,
            'image_url': None,
            'local_path': None,
            'download_success': False,
            'validation_passed': False,
            'validation_details': {},
            'base_image_path': base_image_path,
            'attempts': 1
        }
        
        try:
            logger.info(f"🎨 Single generation attempt (no retries)")
            
            # Step 1: Generate image (get URL only)
            self.rate_limiter.wait_if_needed()
            time.sleep(random.uniform(0.1, 0.5))
            
            base_image_data_url = self.encode_image_to_data_url(base_image_path)
            clean_prompt = self.aggressive_ascii_clean(prompt)
            
            input_data = {
                "input_image": base_image_data_url,
                "prompt": clean_prompt,
                "aspect_ratio": 'match_input_image',
                "safety_tolerance": 2,
                "output_format": 'png',
                "output_quality": 80,
                "prompt_upsampling": False,
                "guidance_scale": 3.5,
                "num_inference_steps": 28,
                "strength": 0.8,
            }
            
            input_data = {k: v for k, v in input_data.items() if v is not None}
            
            logger.info(f"Generating image with prompt: '{clean_prompt[:100]}...'")
            
            output_url = replicate.run("black-forest-labs/flux-kontext-max", input=input_data)
            
            if output_url:
                logger.info(f"✅ Image generated: {output_url}")
                result['image_url'] = output_url
                
                # Step 2: Validate image from URL (before download)
                logger.info("🔍 Validating generated image...")
                validation_result = self.validate_image_from_url(output_url)
                result['validation_details'] = validation_result
                
                if validation_result['passed']:
                    logger.info("✅ Image passed validation! Downloading...")
                    
                    # Step 3: Download only if validation passed
                    download_success = self.download_image_sync(output_url, output_path)
                    
                    if download_success:
                        result['success'] = True
                        result['local_path'] = output_path
                        result['download_success'] = True
                        result['validation_passed'] = True
                        logger.info("🎉 Image generated, validated, and downloaded successfully!")
                    else:
                        logger.error("❌ Download failed after successful validation")
                        
                else:
                    logger.warning(f"❌ Image failed validation: {validation_result['reason']}")
                    logger.info("🚫 No retries - moving to next scene")
                    
            else:
                logger.error("❌ No output received from the model")
                
        except Exception as e:
            logger.error(f"❌ Error in generation/validation process: {e}")
        
        return result

    # ======================
    # EXISTING METHODS (Keep all existing logic for scene generation)
    # ======================

    def extract_parameters_from_free_text(self, free_text: str) -> Dict:
        """Extract location, activity, outfit, etc. from natural language free text"""
        if not free_text or not free_text.strip():
            return {}
        
        extraction_prompt = f"""
        Analyze this free text and extract specific parameters if they are mentioned:
        
        TEXT: "{free_text}"
        
        Extract these parameters ONLY if explicitly mentioned in the text:
        1. Location (places, cities, venues, geographic locations)
        2. Activity (what they're doing, sports, actions, events)
        3. Outfit/Style (clothing descriptions, fashion styles, attire)
        4. Weather/Lighting (atmospheric conditions, lighting, time of day)
        5. Vibe/Mood (emotional tone, atmosphere, feeling)
        6. Occasion (events, purposes, special occasions)
        
        IMPORTANT: Only extract parameters that are clearly mentioned. If not mentioned, return null.
        
        Respond in this exact JSON format:
        {{
            "location": "extracted location or null",
            "activity": "extracted activity or null", 
            "outfit": "extracted outfit or null",
            "weather": "extracted weather or null",
            "vibe": "extracted vibe or null",
            "occasion": "extracted occasion or null"
        }}
        """
        
        try:
            response = self.call_gemini(extraction_prompt)
            clean_response = self.clean_and_sanitize_text(response)
            
            # Extract JSON from response
            extracted_params = self.extract_json_from_validation_response(clean_response)
            
            if extracted_params:
                # Clean up null values and empty strings
                cleaned_params = {}
                for key, value in extracted_params.items():
                    if value and value.lower() not in ['null', 'none', '']:
                        cleaned_params[key] = value.strip()
                
                logger.info(f"Extracted parameters from free text: {cleaned_params}")
                return cleaned_params
            else:
                logger.warning("Failed to parse extracted parameters from free text")
                return {}
                
        except Exception as e:
            logger.error(f"Error extracting parameters from free text: {e}")
            return {}

    def extract_inputs_from_form(self, form_data: Dict) -> SimplifiedInputs:
        inputs = SimplifiedInputs()
        inputs.gender = form_data['gender']
        
        # STEP 1: Extract parameters from free text first
        extracted_params = {}
        if form_data.get('free_text'):
            extracted_params = self.extract_parameters_from_free_text(form_data['free_text'])
        
        # STEP 2: Use extracted parameters as primary, form fields as fallback
        inputs.location = extracted_params.get('location') or (form_data['location'] if form_data['location'] else None)
        inputs.activity = extracted_params.get('activity') or (form_data['activity'] if form_data['activity'] else None)  
        inputs.outfit = extracted_params.get('outfit') or (form_data['style'] if form_data['style'] else None)
        inputs.image_link = None
        
        # STEP 3: Combine all context for free_text (extracted + form fields)
        free_text_parts = []
        if form_data.get('free_text'):
            free_text_parts.append(f"Original text: {form_data['free_text']}")
        
        # Add form fields that weren't extracted
        weather_context = extracted_params.get('weather') or form_data.get('weather')
        vibe_context = extracted_params.get('vibe') or form_data.get('vibe')
        occasion_context = extracted_params.get('occasion') or form_data.get('occasion')
        
        if weather_context:
            free_text_parts.append(f"Weather: {weather_context}")
        if vibe_context:
            free_text_parts.append(f"Vibe: {vibe_context}")
        if occasion_context:
            free_text_parts.append(f"Occasion: {occasion_context}")
        
        inputs.free_text = "; ".join(free_text_parts) if free_text_parts else None
        
        logger.info(f"Final extracted inputs - Location: {inputs.location}, Activity: {inputs.activity}, Outfit: {inputs.outfit}")
        
        return inputs
    
    def interpret_vectors(self, inputs: SimplifiedInputs) -> InterpretedVectors:
        context_info = []
        if inputs.location:
            context_info.append(f"Location: {inputs.location}")
        if inputs.activity:
            context_info.append(f"Activity/Occasion: {inputs.activity}")
        if inputs.outfit:
            context_info.append(f"Outfit: {inputs.outfit}")
        if inputs.free_text:
            context_info.append(f"Additional context: {inputs.free_text}")
        
        context_string = "; ".join(context_info) if context_info else "No specific context provided"
        
        vector_interpretation_prompt = f"""
        Analyze this fashion photography context for a {inputs.gender} and interpret these EXACT vectors:
        
        CONTEXT: {context_string}
        
        PRIORITIZE USER INPUT - don't override explicit information they provided.
        
        Interpret these 7 vectors:
        
        1. AGE_GENERATION: What age group fits this context? (teen/young_adult/mature/middle_aged)
        2. SCENE_MOOD: What's the overall mood/vibe? (romantic/professional/casual/fun/elegant/adventure/cozy)
        3. SEASON: What season fits best? (spring/summer/fall/winter)
        4. HAIR_STYLE: What hair style fits? (long_flowing/short_modern/curly_natural/straight_sleek/updo_elegant/messy_casual)
        5. WEATHER_CONTEXT: What weather context? (sunny_bright/cloudy_soft/golden_hour/dramatic_lighting)
        6. POSE_TYPE: Should pose be fashion_out (editorial) or activity_based (natural)? (fashion_out/activity_based)
        7. COLOR_PALETTE: What color approach? (monochrome/vibrant/neutral/earth_tones/bold_colors/pastels)
        
        Format response EXACTLY as:
        Age_Generation: [value]
        Scene_Mood: [value]
        Season: [value]
        Hair_Style: [value]
        Weather_Context: [value]
        Pose_Type: [value]
        Color_Palette: [value]
        
        Keep each value concise - 1-2 words maximum.
        Base interpretations on the provided context and what makes sense together.
        """
        
        try:
            interpretation_result = self.call_gemini(vector_interpretation_prompt)
            interpretation_result = self.clean_and_sanitize_text(interpretation_result)
            
            vectors = InterpretedVectors()
            lines = interpretation_result.strip().split('\n')
            
            for line in lines:
                if ':' in line:
                    key, value = line.split(':', 1)
                    key = key.strip().lower().replace('_', '')
                    value = value.strip()
                    
                    if 'age' in key:
                        vectors.age_generation = value
                    elif 'scene' in key or 'mood' in key:
                        vectors.scene_mood = value
                    elif 'season' in key:
                        vectors.season = value
                    elif 'hair' in key:
                        vectors.hair_style = value
                    elif 'weather' in key:
                        vectors.weather_context = value
                    elif 'pose' in key:
                        vectors.pose_type = value
                    elif 'color' in key:
                        vectors.color_palette = value
            
            return vectors
            
        except Exception as e:
            logger.error(f"Error interpreting vectors: {e}")
            default_vectors = InterpretedVectors()
            default_vectors.age_generation = "young_adult"
            default_vectors.scene_mood = "stylish"
            default_vectors.season = "summer"
            default_vectors.hair_style = "natural"
            default_vectors.weather_context = "sunny_bright"
            default_vectors.pose_type = "activity_based"
            default_vectors.color_palette = "neutral"
            return default_vectors
    
    @retry(stop=stop_after_attempt(3), wait=wait_fixed(2))
    def determine_vibe_context(self, inputs: SimplifiedInputs, vectors: InterpretedVectors) -> VibeContext:
        vibe_context = VibeContext()
        
        context_elements = []
        if inputs.activity:
            context_elements.append(f"Activity/Occasion: {inputs.activity}")
        if inputs.free_text:
            context_elements.append(f"Free text: {inputs.free_text}")
        if inputs.location:
            context_elements.append(f"Location: {inputs.location}")
        if inputs.outfit:
            context_elements.append(f"Outfit: {inputs.outfit}")
        
        context_string = "; ".join(context_elements) if context_elements else "No specific context provided"
        
        vibe_extraction_prompt = f"""
        You are analyzing context to determine the DOMINANT VIBE/OCCASION for a candid photography session.
        
        CONTEXT: {context_string}
        VECTOR MOOD: {vectors.scene_mood} (fallback reference)
        
        Your task:
        1. Extract the dominant vibe/occasion from the context
        2. Identify the primary source of this vibe
        3. Note any secondary vibes present
        4. Explain how this vibe should influence candid scene creation
        
        Priority order for vibe detection:
        1. Explicit vibe/occasion mentioned in activity or free text
        2. Implied vibe from activity + location + outfit combination  
        3. Inferred from overall context and setting
        4. Fallback to vector scene_mood
        
        Format response as:
        Dominant_Vibe: [single descriptive term]
        Vibe_Source: [activity/free_text/inferred/vectors]
        Secondary_Vibes: [comma-separated list or "none"]
        Context_Description: [1-2 sentences explaining how this vibe influences scene creation]
        """
        
        try:
            vibe_result = self.call_gemini(vibe_extraction_prompt)
            vibe_result = self.clean_and_sanitize_text(vibe_result)
            
            lines = vibe_result.strip().split('\n')
            for line in lines:
                if ':' in line:
                    key, value = line.split(':', 1)
                    key = key.strip().lower().replace('_', '')
                    value = value.strip()
                    
                    if 'dominant' in key or 'dominantvibe' in key:
                        vibe_context.dominant_vibe = value
                    elif 'source' in key or 'vibesource' in key:
                        vibe_context.vibe_source = value
                    elif 'secondary' in key:
                        if value.lower() != 'none':
                            vibe_context.secondary_vibes = [v.strip() for v in value.split(',')]
                    elif 'context' in key or 'description' in key:
                        vibe_context.context_description = value
            
            if not vibe_context.dominant_vibe:
                vibe_context.dominant_vibe = vectors.scene_mood
                vibe_context.vibe_source = 'vectors'
                vibe_context.context_description = f"Using vector-based {vectors.scene_mood} mood as dominant vibe"
            
            return vibe_context
            
        except Exception as e:
            logger.error(f"Error determining vibe context: {e}")
            vibe_context.dominant_vibe = vectors.scene_mood
            vibe_context.vibe_source = 'vectors'
            vibe_context.context_description = f"Fallback to {vectors.scene_mood} mood from vectors"
            return vibe_context
    
    def extract_json_from_response(self, response: str) -> Optional[List[Dict]]:
        try:
            response = self.clean_and_sanitize_text(response)
            return json.loads(response.strip())
        except json.JSONDecodeError:
            pass
        
        try:
            json_match = re.search(r'```(?:json)?\s*(\[.*?\])\s*```', response, re.DOTALL)
            if json_match:
                json_text = self.clean_and_sanitize_text(json_match.group(1))
                return json.loads(json_text)
        except json.JSONDecodeError:
            pass
        
        try:
            json_match = re.search(r'(\[.*\])', response, re.DOTALL)
            if json_match:
                json_text = self.clean_and_sanitize_text(json_match.group(1))
                return json.loads(json_text)
        except json.JSONDecodeError:
            pass
        
        logger.warning(f"Failed to extract JSON from response: {response[:200]}...")
        return None
    
    def build_activity_constraints(self, activity: str) -> str:
        if not activity:
            return "No specific activity constraints - lifestyle photography"
        
        activity_lower = activity.lower()
        
        if 'football' in activity_lower or 'soccer' in activity_lower:
            return "ALL scenes must include football elements: ball, kicking, running, football gear, players, goal posts, field markings, or football-related actions"
        elif 'tennis' in activity_lower:
            return "ALL scenes must include tennis elements: racket, ball, court, net, tennis attire, serving, hitting, or tennis-related movements"
        elif 'basketball' in activity_lower:
            return "ALL scenes must include basketball elements: ball, hoop, dribbling, shooting, court, basketball shoes, or basketball-related actions"
        elif 'running' in activity_lower or 'jogging' in activity_lower:
            return "ALL scenes must show running/jogging elements: running motion, running gear, paths/tracks, stretching, or fitness-related activities"
        elif 'swimming' in activity_lower:
            return "ALL scenes must include swimming elements: pool/water, swimwear, swimming motions, poolside, or water-related activities"
        elif 'date' in activity_lower:
            return "ALL scenes must maintain romantic date context: intimate conversations, shared activities, romantic gestures, or couple interactions"
        elif 'party' in activity_lower or 'celebration' in activity_lower:
            return "ALL scenes must include party/celebration elements: social interactions, festive atmosphere, drinks, dancing, or celebratory gestures"
        elif 'work' in activity_lower or 'office' in activity_lower or 'business' in activity_lower:
            return "ALL scenes must include work/business elements: professional interactions, office environment, business attire, meetings, or work-related activities"
        elif 'shopping' in activity_lower:
            return "ALL scenes must include shopping elements: stores, bags, trying items, browsing, or shopping-related activities"
        elif 'cooking' in activity_lower or 'kitchen' in activity_lower:
            return "ALL scenes must include cooking elements: kitchen setting, ingredients, cooking actions, utensils, or food preparation"
        else:
            return f"ALL scenes must relate to and include elements of: {activity} - ensure activity-specific props, actions, or context are present"
    
    def build_outfit_constraints(self, outfit: str) -> str:
        if not outfit:
            return "Contextually appropriate attire for the activity and setting"
        
        return f"Core outfit must be: {outfit} - can show variations (pristine/worn/styled differently) but MUST maintain the specified outfit elements"
    
    def build_location_constraints(self, location: str) -> str:
        if not location:
            return "Appropriate setting for the activity context"
        
        return f"ALL scenes must be within/around: {location} - can vary specific spots but MUST stay within this location context"
    
    def generate_four_candid_scenes(self, inputs: SimplifiedInputs, vectors: InterpretedVectors, 
                                   vibe_context: VibeContext) -> List[CandidScene]:
        activity_constraints = self.build_activity_constraints(inputs.activity)
        outfit_constraints = self.build_outfit_constraints(inputs.outfit)
        location_constraints = self.build_location_constraints(inputs.location)
        
        context_elements = []
        context_elements.append(f"Subject: {vectors.age_generation} {inputs.gender}")
        context_elements.append(f"Activity: {inputs.activity or 'lifestyle photography'}")
        context_elements.append(f"Location: {inputs.location or 'contextual setting'}")
        context_elements.append(f"Outfit: {inputs.outfit or 'appropriate attire'}")
        context_elements.append(f"Dominant Vibe: {vibe_context.dominant_vibe}")
        if vibe_context.secondary_vibes:
            context_elements.append(f"Secondary Vibes: {', '.join(vibe_context.secondary_vibes)}")
        context_elements.append(f"Season: {vectors.season}")
        context_elements.append(f"Lighting: {vectors.weather_context}")
        context_elements.append(f"Color Palette: {vectors.color_palette}")
        
        if inputs.free_text:
            context_elements.append(f"Additional Context: {inputs.free_text}")
        
        context_string = "; ".join(context_elements)
        
        candid_photographer_prompt = f"""
        You are a renowned candid photographer known for capturing authentic, unposed moments that tell stories.
        
        ASSIGNMENT CONTEXT: {context_string}
        
        VIBE INFLUENCE: {vibe_context.context_description}
        
        ⚠️ CRITICAL ADHERENCE REQUIREMENTS (MUST FOLLOW STRICTLY):
        
        1. ACTIVITY CONSTRAINTS: {activity_constraints}
        2. OUTFIT CONSTRAINTS: {outfit_constraints}  
        3. LOCATION CONSTRAINTS: {location_constraints}
        
        🎯 YOUR MISSION: Create 4 DISTINCT candid scenes that capture different moments WITHIN the same activity context.
        All scenes MUST maintain the core activity elements while showing different phases/moments.
        
        SCENE VARIETY RULES:
        - Same core activity, different moments/phases (before/during/peak/after)
        - Same core outfit, different states (pristine/active/relaxed/post-activity)
        - Same location context, different spots/angles within that setting
        - All scenes must feel authentic and unposed
        
        For each scene, define these elements:
        
        1. SCENE_TITLE: Brief descriptive name (3-5 words)
        2. SITUATION: What natural moment/action is happening (MUST relate to core activity)
        3. POSE_BODY_LANGUAGE: How they're naturally positioned/moving
        4. EXPRESSION: Authentic facial expression for this moment
        5. COMPOSITION: Camera angle/framing that feels candid
        6. OUTFIT_CONTEXT: How the outfit appears/is worn in this specific situation  
        7. ENVIRONMENTAL_DETAILS: Background elements that enhance authenticity
        8. LIGHTING_MOOD: Natural lighting that supports the scene and vibe
        
        Remember: Each scene should feel like a spontaneous capture within the SAME ACTIVITY CONTEXT while maintaining the {vibe_context.dominant_vibe} vibe throughout.
        
        IMPORTANT: Respond with ONLY valid JSON. No markdown formatting, no extra text. Just a clean JSON array.
        
        [
          {{
            "scene_number": 1,
            "scene_title": "...",
            "situation": "...",
            "pose_body_language": "...",
            "expression": "...",
            "composition": "...",
            "outfit_context": "...",
            "environmental_details": "...",
            "lighting_mood": "..."
          }},
          {{
            "scene_number": 2,
            "scene_title": "...",
            "situation": "...",
            "pose_body_language": "...",
            "expression": "...",
            "composition": "...",
            "outfit_context": "...",
            "environmental_details": "...",
            "lighting_mood": "..."
          }},
          {{
            "scene_number": 3,
            "scene_title": "...",
            "situation": "...",
            "pose_body_language": "...",
            "expression": "...",
            "composition": "...",
            "outfit_context": "...",
            "environmental_details": "...",
            "lighting_mood": "..."
          }},
          {{
            "scene_number": 4,
            "scene_title": "...",
            "situation": "...",
            "pose_body_language": "...",
            "expression": "...",
            "composition": "...",
            "outfit_context": "...",
            "environmental_details": "...",
            "lighting_mood": "..."
          }}
        ]
        """
        
        try:
            scenes_result = self.call_gemini(candid_photographer_prompt)
            scenes_result = self.clean_and_sanitize_text(scenes_result)
            logger.info(f"Raw Gemini response for scenes: {scenes_result[:500]}...")
            
            scenes_data = self.extract_json_from_response(scenes_result)
            
            if scenes_data and isinstance(scenes_data, list):
                candid_scenes = []
                for i, scene_data in enumerate(scenes_data[:4]):
                    scene = CandidScene()
                    scene.scene_number = i + 1
                    scene.scene_title = self.clean_and_sanitize_text(scene_data.get('scene_title', f'Scene {i+1}'))
                    scene.situation = self.clean_and_sanitize_text(scene_data.get('situation', ''))
                    scene.pose_body_language = self.clean_and_sanitize_text(scene_data.get('pose_body_language', ''))
                    scene.expression = self.clean_and_sanitize_text(scene_data.get('expression', ''))
                    scene.composition = self.clean_and_sanitize_text(scene_data.get('composition', ''))
                    scene.outfit_context = self.clean_and_sanitize_text(scene_data.get('outfit_context', ''))
                    scene.environmental_details = self.clean_and_sanitize_text(scene_data.get('environmental_details', ''))
                    scene.lighting_mood = self.clean_and_sanitize_text(scene_data.get('lighting_mood', ''))
                    candid_scenes.append(scene)
                
                while len(candid_scenes) < 4:
                    fallback_scene = CandidScene()
                    fallback_scene.scene_number = len(candid_scenes) + 1
                    fallback_scene.scene_title = f"Natural Moment {len(candid_scenes) + 1}"
                    fallback_scene.situation = f"Authentic {vibe_context.dominant_vibe} moment"
                    fallback_scene.pose_body_language = f"Natural {vectors.age_generation} positioning"
                    fallback_scene.expression = f"{vibe_context.dominant_vibe} expression"
                    fallback_scene.composition = "Candid street photography style"
                    fallback_scene.outfit_context = inputs.outfit or "contextually appropriate attire"
                    fallback_scene.environmental_details = f"{inputs.location or 'appropriate setting'} background"
                    fallback_scene.lighting_mood = vectors.weather_context
                    candid_scenes.append(fallback_scene)
                
                return candid_scenes[:4]
            
            else:
                logger.warning("JSON parsing failed, using fallback scenes")
                return self.generate_fallback_scenes(inputs, vectors, vibe_context)
                
        except Exception as e:
            logger.error(f"Error generating candid scenes: {e}")
            return self.generate_fallback_scenes(inputs, vectors, vibe_context)
    
    def generate_fallback_scenes(self, inputs: SimplifiedInputs, vectors: InterpretedVectors, 
                               vibe_context: VibeContext) -> List[CandidScene]:
        fallback_scenes = []
        
        if inputs.activity and 'football' in inputs.activity.lower():
            scene_templates = [
                ("Pre-Game Ready", "preparing for football match", "focused"),
                ("Mid-Action Play", "actively playing football", "intense"),
                ("Victory Moment", "celebrating football success", "triumphant"),
                ("Post-Game Cool", "relaxing after football", "satisfied")
            ]
        elif inputs.activity and 'tennis' in inputs.activity.lower():
            scene_templates = [
                ("Court Arrival", "arriving at tennis court", "eager"),
                ("Serve Power", "serving tennis ball", "concentrated"),
                ("Rally Intense", "mid-rally tennis play", "dynamic"),
                ("Match Complete", "finishing tennis match", "accomplished")
            ]
        else:
            scene_templates = [
                ("Arrival Moment", "approaching/entering the setting", "anticipatory"),
                ("Active Moment", "engaged in main activity", "focused"),
                ("Pause Moment", "taking a break/resting", "relaxed"),
                ("Departure Moment", "finishing/leaving", "satisfied")
            ]
        
        for i, (title, situation, expression) in enumerate(scene_templates):
            scene = CandidScene()
            scene.scene_number = i + 1
            scene.scene_title = title
            scene.situation = f"{situation} with {vibe_context.dominant_vibe} energy"
            scene.pose_body_language = f"Natural {vectors.age_generation} {situation}"
            scene.expression = f"{expression} {vibe_context.dominant_vibe} expression"
            scene.composition = "Candid documentary style"
            scene.outfit_context = inputs.outfit or f"contextual {vibe_context.dominant_vibe} attire"
            scene.environmental_details = f"{inputs.location or 'appropriate setting'} with natural elements"
            scene.lighting_mood = f"{vectors.weather_context} enhancing {vibe_context.dominant_vibe} mood"
            fallback_scenes.append(scene)
        
        return fallback_scenes
    
    @retry(stop=stop_after_attempt(3), wait=wait_fixed(2))
    def convert_scene_to_kontext_prompt(self, scene: CandidScene, inputs: SimplifiedInputs, 
                                      vectors: InterpretedVectors, vibe_context: VibeContext) -> str:
        kontext_optimization_prompt = f"""
        Convert this candid scene into a FLUX Kontext Max optimized prompt that captures every detail accurately.
        
        SCENE DETAILS:
        - Title: {scene.scene_title}
        - Situation: {scene.situation}
        - Pose/Body Language: {scene.pose_body_language}
        - Expression: {scene.expression}
        - Composition: {scene.composition}
        - Outfit Context: {scene.outfit_context}
        - Environmental Details: {scene.environmental_details}
        - Lighting: {scene.lighting_mood}
        
        SUBJECT: {vectors.age_generation} {inputs.gender}
        VIBE: {vibe_context.dominant_vibe}
        SEASON: {vectors.season}
        HAIR: {vectors.hair_style}
        COLORS: {vectors.color_palette}
        
        Create a detailed prompt that:
        1. Describes the exact scene situation and moment
        2. Specifies natural pose and authentic expression
        3. Details the outfit in this specific context
        4. Describes environmental elements and background
        5. Includes lighting and atmospheric details
        6. Maintains the {vibe_context.dominant_vibe} vibe throughout
        7. Emphasizes natural, candid, unposed quality
        
        Write as a flowing paragraph that Kontext Max can interpret to generate this exact candid scene.
        Focus on natural lighting, authentic moments, and environmental storytelling.
        IMPORTANT: Use only simple ASCII characters in your response - no smart quotes, em-dashes, or special characters.
        """
        
        try:
            kontext_prompt = self.call_gemini(kontext_optimization_prompt)
            sanitized_prompt = self.clean_and_sanitize_text(kontext_prompt)
            logger.info(f"Kontext prompt sanitized: {len(kontext_prompt)} -> {len(sanitized_prompt)} chars")
            return sanitized_prompt
        except Exception as e:
            logger.error(f"Error converting scene to Kontext prompt: {e}")
            fallback_prompt = f"Candid photograph of {vectors.age_generation} {inputs.gender} {scene.situation}, {scene.pose_body_language}, {scene.expression}, wearing {scene.outfit_context}, {scene.environmental_details}, {scene.lighting_mood}, {vibe_context.dominant_vibe} atmosphere, natural unposed moment, {vectors.color_palette} colors, {vectors.season} season"
            return self.clean_and_sanitize_text(fallback_prompt)

    # ======================
    # ENHANCED PROCESSING WITH FACE SWAP
    # ======================
    
    def save_uploaded_selfie(self, uploaded_file, temp_dir: str = "temp_selfie") -> str:
        """Save uploaded selfie to temporary directory"""
        try:
            # Ensure temp directory exists
            os.makedirs(temp_dir, exist_ok=True)
            
            # Save selfie with unique filename
            unique_id = str(uuid.uuid4())[:8]
            selfie_path = os.path.join(temp_dir, f"selfie_{unique_id}.jpg")
            
            # Convert uploaded file to image and save
            image = Image.open(uploaded_file)
            # Convert to RGB if needed (remove alpha channel)
            if image.mode in ('RGBA', 'LA', 'P'):
                image = image.convert('RGB')
            image.save(selfie_path, 'JPEG', quality=95)
            
            logger.info(f"Selfie saved to: {selfie_path}")
            return selfie_path
            
        except Exception as e:
            logger.error(f"Error saving selfie: {e}")
            raise
    
    def process_streamlit_input_with_faceswap(self, form_data: Dict, uploaded_selfie=None) -> Dict:
        """Enhanced processing that includes face swap functionality"""
        try:
            # Extract inputs (includes free text parameter extraction)
            inputs = self.extract_inputs_from_form(form_data)
            
            # Store extracted parameters for display
            extracted_params_summary = {}
            if form_data.get('free_text'):
                extracted_params_summary = self.extract_parameters_from_free_text(form_data['free_text'])
            
            # Interpret vectors
            vectors = self.interpret_vectors(inputs)
            
            # Determine vibe context
            vibe_context = self.determine_vibe_context(inputs, vectors)
            
            # Generate 4 candid scenes
            candid_scenes = self.generate_four_candid_scenes(inputs, vectors, vibe_context)
            
            # Convert scenes to prompts and generate reference images
            config = KontextConfig(self.gender, "streamlit_images")
            scene_results = []
            
            # Phase 1: Generate reference images
            for scene in candid_scenes:
                kontext_prompt = self.convert_scene_to_kontext_prompt(scene, inputs, vectors, vibe_context)
                
                # Generate filename for reference image
                reference_filename = self.sanitize_filename(f"ref_scene_{scene.scene_number}_{scene.scene_title}.png")
                reference_path = str(config.reference_folder / reference_filename)
                
                # Generate and validate reference image
                image_result = self.generate_and_validate_image(config.input_image, kontext_prompt, reference_path)
                
                scene_result = {
                    'scene_number': scene.scene_number,
                    'scene_title': scene.scene_title,
                    'kontext_prompt': kontext_prompt,
                    'reference_success': image_result['success'],
                    'reference_validation_passed': image_result['validation_passed'],
                    'reference_validation_details': image_result['validation_details'],
                    'reference_path': image_result.get('local_path'),
                    'reference_url': image_result.get('image_url'),
                    'reference_filename': reference_filename,
                    'faceswap_success': False,
                    'faceswap_path': None,
                    'faceswap_filename': None,
                    'attempts': image_result.get('attempts', 1)
                }
                
                scene_results.append(scene_result)
            
            # Phase 2: Face swap processing (if selfie provided and reference images exist)
            successful_references = [s for s in scene_results if s['reference_success'] and s['reference_validation_passed']]
            
            if uploaded_selfie and successful_references:
                try:
                    # Save selfie to temporary directory
                    selfie_path = self.save_uploaded_selfie(uploaded_selfie)
                    
                    # Process face swap for each successful reference image
                    for scene_result in successful_references:
                        try:
                            # Generate face swap filename
                            faceswap_filename = self.sanitize_filename(f"faceswap_scene_{scene_result['scene_number']}_{scene_result['scene_title']}.png")
                            
                            # Process face swap (this will handle uploading both images internally)
                            def progress_callback(msg):
                                logger.info(f"Scene {scene_result['scene_number']}: {msg}")
                            
                            faceswap_path = self.face_swap_processor.process_face_swap(
                                scene_result['reference_path'],  # Local reference image
                                selfie_path,  # Local selfie
                                faceswap_filename,
                                progress_callback
                            )
                            
                            if faceswap_path:
                                scene_result['faceswap_success'] = True
                                scene_result['faceswap_path'] = faceswap_path
                                scene_result['faceswap_filename'] = faceswap_filename
                                logger.info(f"✅ Face swap completed for scene {scene_result['scene_number']}")
                            else:
                                logger.warning(f"❌ Face swap failed for scene {scene_result['scene_number']}")
                                
                        except Exception as e:
                            logger.error(f"Face swap error for scene {scene_result['scene_number']}: {e}")
                            scene_result['faceswap_success'] = False
                
                except Exception as e:
                    logger.error(f"Error in face swap setup: {e}")
            
            return {
                'success': True,
                'inputs': inputs,
                'vectors': vectors,
                'vibe_context': vibe_context,
                'scenes': scene_results,
                'extracted_params_summary': extracted_params_summary,
                'has_faceswap': uploaded_selfie is not None,
                'error': None
            }
            
        except Exception as e:
            logger.error(f"Error processing Streamlit input with face swap: {e}")
            return {
                'success': False,
                'error': str(e)
            }

    # Keep the original method for backward compatibility
    def process_streamlit_input(self, form_data: Dict) -> Dict:
        """Original processing method without face swap"""
        return self.process_streamlit_input_with_faceswap(form_data, None)


# ======================
# UTILITY FUNCTIONS
# ======================

def load_image_as_bytes(image_path: str) -> bytes:
    """Load image file as bytes for download"""
    try:
        with open(image_path, "rb") as f:
            return f.read()
    except Exception as e:
        logger.error(f"Error loading image {image_path}: {e}")
        return b""

def create_zip_file(image_paths: List[str], filenames: List[str]) -> bytes:
    """Create ZIP file containing all images"""
    zip_buffer = io.BytesIO()
    
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        for image_path, filename in zip(image_paths, filenames):
            if os.path.exists(image_path):
                zip_file.write(image_path, filename)
    
    zip_buffer.seek(0)
    return zip_buffer.getvalue()


# ======================
# ENHANCED STREAMLIT INTERFACE
# ======================

def main():
    st.set_page_config(
        page_title="🎬 Enhanced Candid Scene Generator with Face Swap",
        page_icon="🎬",
        layout="wide"
    )
    
    st.title("🎬 AI Image Creation with Face Swap")
    st.markdown("*Generate candid scenes and optionally apply face swap using your selfie*")
    
    # Check for required files
    required_files = ["mid.png", "lean.png", SERVICE_ACCOUNT_FILE]
    missing_files = [f for f in required_files if not os.path.exists(f)]
    
    if missing_files:
        st.error(f"❌ Missing required files: {', '.join(missing_files)}")
        st.stop()
    
    # ComfyUI connection test
    with st.sidebar:
        st.header("🔧 ComfyUI Settings")
        
        # Test ComfyUI connection
        if st.button("🔗 Test ComfyUI Connection"):
            try:
                client = ComfyUIClient(COMFYUI_SERVER_ADDRESS)
                response = requests.get(f"http://{COMFYUI_SERVER_ADDRESS}{COMFYUI_BASE_PATH}/system_stats", timeout=5)
                if response.status_code == 200:
                    st.success("✅ ComfyUI server connected!")
                    result = response.json()
                    st.json(result)
                else:
                    st.warning("⚠️ ComfyUI server not responding")
            except Exception as e:
                st.error(f"❌ ComfyUI connection failed: {e}")
        
        st.markdown(f"**Server:** `{COMFYUI_SERVER_ADDRESS}{COMFYUI_BASE_PATH}`")
        st.markdown("Make sure ComfyUI is running with required models")
    
    # Input form
    with st.form("enhanced_scene_generator"):
        st.markdown("### 🔧 Scene Configuration")
        
        # Gender selection
        gender = st.selectbox("👤 Gender", ["Male", "Female"])
        
        # NEW: Selfie upload
        st.markdown("### 📸 Face Swap (Optional)")
        uploaded_selfie = st.file_uploader(
            "Upload Selfie for Face Swap", 
            type=['png', 'jpg', 'jpeg'],
            help="Upload your selfie to swap faces in the generated scenes. Leave empty to generate reference images only."
        )
        
        if uploaded_selfie:
            # Show selfie preview
            col1, col2 = st.columns([1, 3])
            with col1:
                st.image(uploaded_selfie, caption="Uploaded Selfie", width=150)
            with col2:
                st.info("✨ Face swap will be applied to all successfully generated and validated scenes")
        
        st.markdown("### 📝 Scene Details")
        
        # Free text input
        free_text = st.text_area(
            "💭 Free Text", 
            placeholder="Describe any additional context, mood, or specific details you want in the scenes...", 
            height=100
        )
        
        # Input fields in columns
        col1, col2 = st.columns(2)
        
        with col1:
            location = st.text_input("📍 Location", placeholder="e.g., Paris, NYC, Beach")
            activity = st.text_input("🎯 Activity", placeholder="e.g., tennis, date, shopping") 
            style = st.text_input("👕 Style/Outfit", placeholder="e.g., casual dress, tennis outfit")
        
        with col2:
            weather = st.text_input("🌤️ Weather", placeholder="e.g., sunny, cloudy, golden hour, dramatic lighting")
            vibe = st.text_input("✨ Vibe", placeholder="e.g., romantic, professional, casual")
            occasion = st.text_input("🎉 Occasion", placeholder="e.g., date night, work meeting")
        
        # Generate button
        generate_btn = st.form_submit_button("🎬 Generate Enhanced Scenes", type="primary")
    
    # Processing
    if generate_btn:
        # Prepare form data
        form_data = {
            'gender': gender.lower(),
            'free_text': free_text.strip() if free_text else "",
            'location': location.strip() if location else "",
            'activity': activity.strip() if activity else "",
            'style': style.strip() if style else "",
            'weather': weather.strip() if weather else "",
            'vibe': vibe.strip() if vibe else "",
            'occasion': occasion.strip() if occasion else ""
        }
        
        # Enhanced progress tracking
        progress_container = st.container()
        
        with progress_container:
            progress_bar = st.progress(0)
            status_container = st.empty()
            
            try:
                # Initialize generator
                status_container.info("🚀 Initializing enhanced generator...")
                progress_bar.progress(5)
                
                generator = EnhancedCandidSceneGenerator(form_data['gender'])
                
                # Step 1: Analyze inputs and extract from free text
                status_container.info("🔍 Extracting parameters from free text...")
                progress_bar.progress(10)
                
                # Step 2: Generate scene prompts
                status_container.info("📝 Generating scene prompts...")
                progress_bar.progress(25)
                
                # Step 3: Create reference images
                status_container.info("🎨 Creating reference images...")
                progress_bar.progress(40)
                
                # Step 4: Validate reference images
                status_container.info("✅ Validating generated scenes...")
                progress_bar.progress(55)
                
                # Process the input (includes reference image generation)
                if uploaded_selfie:
                    status_container.info("🖼️ Preparing reference images for face swap...")
                    progress_bar.progress(70)
                    
                    result = generator.process_streamlit_input_with_faceswap(
                        form_data, 
                        uploaded_selfie
                    )
                    
                    if result['success']:
                        status_container.info("👤 Processing face swap...")
                        progress_bar.progress(85)
                        
                        # Face swap processing happens within the method
                        status_container.info("🔄 Finalizing face-swapped images...")
                        progress_bar.progress(95)
                else:
                    result = generator.process_streamlit_input(form_data)
                
                if result['success']:
                    # Complete
                    status_container.success("✅ Generation complete!")
                    progress_bar.progress(100)
                    
                    # Display results
                    st.markdown("---")
                    
                    # Show parameter extraction results
                    if result.get('extracted_params_summary'):
                        with st.expander("📋 Extracted Parameters from Free Text"):
                            st.json(result['extracted_params_summary'])
                    
                    scenes = result['scenes']
                    successful_references = [s for s in scenes if s['reference_success'] and s['reference_validation_passed']]
                    
                    if uploaded_selfie:
                        successful_faceswaps = [s for s in scenes if s.get('faceswap_success', False)]
                        
                        if successful_faceswaps:
                            st.subheader("🎭 Face-Swapped Results")
                            st.success(f"🎉 Successfully created {len(successful_faceswaps)}/4 face-swapped scenes!")
                            
                            # Create 2x2 grid for face-swapped images
                            col1, col2 = st.columns(2)
                            
                            # Prepare download data for face-swapped images
                            faceswap_image_paths = []
                            faceswap_image_bytes_list = []
                            faceswap_filenames = []
                            
                            for i, scene in enumerate(successful_faceswaps):
                                if scene['faceswap_path'] and os.path.exists(scene['faceswap_path']):
                                    image_bytes = load_image_as_bytes(scene['faceswap_path'])
                                    faceswap_image_paths.append(scene['faceswap_path'])
                                    faceswap_image_bytes_list.append(image_bytes)
                                    faceswap_filenames.append(scene['faceswap_filename'])
                                    
                                    # Display in appropriate column
                                    target_col = col1 if i % 2 == 0 else col2
                                    
                                    with target_col:
                                        st.image(
                                            scene['faceswap_path'], 
                                            caption=f"🎭 Scene {scene['scene_number']}: {scene['scene_title']} (Face Swapped)", 
                                            use_container_width=True
                                        )
                                        
                                        # Individual download button
                                        if image_bytes:
                                            st.download_button(
                                                f"📥 Download Scene {scene['scene_number']}",
                                                data=image_bytes,
                                                file_name=scene['faceswap_filename'],
                                                mime="image/png"
                                            )
                            
                            # Download all face-swapped scenes as ZIP
                            if len(faceswap_image_paths) > 1:
                                st.markdown("---")
                                zip_data = create_zip_file(faceswap_image_paths, faceswap_filenames)
                                st.download_button(
                                    "📦 Download All Face-Swapped Scenes (ZIP)",
                                    data=zip_data,
                                    file_name="faceswapped_candid_scenes.zip",
                                    mime="application/zip"
                                )
                    
                    # Show reference images section
                    if successful_references:
                        if uploaded_selfie:
                            st.markdown("---")
                            st.subheader("🖼️ Reference Images (Before Face Swap)")
                            with st.expander("View Reference Images", expanded=False):
                                ref_col1, ref_col2 = st.columns(2)
                                
                                for i, scene in enumerate(successful_references):
                                    target_col = ref_col1 if i % 2 == 0 else ref_col2
                                    with target_col:
                                        st.image(
                                            scene['reference_path'], 
                                            caption=f"📷 Reference {scene['scene_number']}: {scene['scene_title']}", 
                                            use_container_width=True
                                        )
                        else:
                            st.subheader("🖼️ Generated and Validated Reference Images")
                            st.success(f"✅ Successfully generated {len(successful_references)}/4 scenes!")
                            
                            # Create 2x2 grid for reference images
                            col1, col2 = st.columns(2)
                            
                            # Prepare download data for reference images
                            ref_image_paths = []
                            ref_image_bytes_list = []
                            ref_filenames = []
                            
                            for i, scene in enumerate(successful_references):
                                if scene['reference_path'] and os.path.exists(scene['reference_path']):
                                    image_bytes = load_image_as_bytes(scene['reference_path'])
                                    ref_image_paths.append(scene['reference_path'])
                                    ref_image_bytes_list.append(image_bytes)
                                    ref_filenames.append(scene['reference_filename'])
                                    
                                    # Display in appropriate column
                                    target_col = col1 if i % 2 == 0 else col2
                                    
                                    with target_col:
                                        st.image(
                                            scene['reference_path'], 
                                            caption=f"✅ Scene {scene['scene_number']}: {scene['scene_title']} (Reference)", 
                                            use_container_width=True
                                        )
                                        
                                        # Individual download button
                                        if image_bytes:
                                            st.download_button(
                                                f"📥 Download Scene {scene['scene_number']}",
                                                data=image_bytes,
                                                file_name=scene['reference_filename'],
                                                mime="image/png"
                                            )
                            
                            # Download all reference scenes as ZIP
                            if len(ref_image_paths) > 1:
                                st.markdown("---")
                                zip_data = create_zip_file(ref_image_paths, ref_filenames)
                                st.download_button(
                                    "📦 Download All Reference Scenes (ZIP)",
                                    data=zip_data,
                                    file_name="reference_candid_scenes.zip",
                                    mime="application/zip"
                                )
                    
                    # Show failed scenes
                    failed_scenes = [s for s in scenes if not s['reference_success'] or not s['reference_validation_passed']]
                    if failed_scenes:
                        st.markdown("---")
                        st.warning(f"⚠️ {len(failed_scenes)} scenes failed validation:")
                        
                        for scene in failed_scenes:
                            with st.expander(f"❌ Scene {scene['scene_number']}: {scene['scene_title']} (Failed)"):
                                st.write(f"**Reference Generation Success:** {scene['reference_success']}")
                                st.write(f"**Validation Passed:** {scene['reference_validation_passed']}")
                                
                                validation_details = scene.get('reference_validation_details', {})
                                if validation_details:
                                    st.write(f"**Failure Reason:** {validation_details.get('reason', 'Unknown')}")
                                    
                                    details = validation_details.get('details', {})
                                    if details:
                                        st.write("**Validation Analysis:**")
                                        st.json(details)
                                
                                st.write(f"**Prompt:** {scene['kontext_prompt'][:200]}...")
                    
                    if not successful_references:
                        st.error("❌ No images were generated successfully. Check logs for details.")
                        
                else:
                    st.error(f"❌ Generation failed: {result['error']}")
                    
            except Exception as e:
                st.error(f"❌ Generation failed: {str(e)}")
                logger.error(f"Enhanced Streamlit processing error: {e}")
                
            finally:
                # Clear progress indicators after a delay
                time.sleep(2)
                progress_container.empty()


# ======================
# MAIN ENTRY POINT
# ======================

if __name__ == "__main__":
    main()