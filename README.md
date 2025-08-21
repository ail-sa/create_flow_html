# Enhanced Candid Scene Generator with Face Swap

AI-powered image generation tool that creates candid photography scenes and applies face swap using ComfyUI.

## Features

- Generate 4 unique candid scenes based on user input
- Extract parameters from natural language descriptions
- Validate generated images using AI
- Optional face swap functionality using uploaded selfie
- Support for various activities, locations, and styles

## Required Base Images

Ensure these files are in your project root:
- `mid.png` - Male base image
- `lean.png` - Female base image

## Configuration

This app requires several API keys and services:
- Replicate API (for FLUX image generation)
- Google Cloud Vertex AI (for Gemini analysis)
- ComfyUI server (for face swap processing)

All credentials are managed through Streamlit secrets for security.

## Deployment

Deployed on Streamlit Community Cloud with secure credential management.
