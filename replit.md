# Advanced OCR Application

## Overview

This is an advanced Optical Character Recognition (OCR) application that processes images and PDF files to extract text and structured data. The application combines sophisticated image preprocessing techniques with intelligent data extraction capabilities to handle various document types including business cards, receipts, and general documents. It provides both console output and JSON file exports for extracted data.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Core Processing Pipeline
The application follows a sequential processing pipeline:
1. **File Input** - Accepts multiple image formats (JPG, PNG) and PDF files from an `input_files` directory
2. **Image Preprocessing** - Applies advanced image enhancement techniques including grayscale conversion, thresholding, deskewing, and denoising
3. **OCR Processing** - Uses Tesseract OCR engine to extract raw text from processed images
4. **Data Extraction** - Applies regex patterns to identify structured data like emails, phone numbers, dates, prices, and URLs
5. **Output Generation** - Produces formatted console output and saves results as JSON files in `output_results` directory

### Image Processing Architecture
The system employs a multi-stage image preprocessing approach:
- **Enhancement Stage** - Converts images to grayscale and applies thresholding for better text contrast
- **Geometric Correction** - Implements deskewing algorithms using Hough line detection to correct document orientation
- **Noise Reduction** - Applies morphological operations and filtering to clean up image artifacts
- **PDF Handling** - Converts PDF pages to images using pdf2image library for unified processing

### Data Extraction Framework
Implements pattern-based structured data extraction:
- **Regex Engine** - Uses compiled regular expressions for efficient pattern matching
- **Multi-format Recognition** - Supports various formats for emails, phone numbers, dates, and monetary values
- **Structured Output** - Organizes extracted data into categorized JSON format for easy consumption

### File Management System
- **Batch Processing** - Processes multiple files automatically from input directory
- **Output Organization** - Creates separate JSON files for each processed input file
- **Directory Structure** - Uses predictable folder structure (`input_files` → processing → `output_results`)

## External Dependencies

### Image Processing Libraries
- **OpenCV (cv2)** - Core computer vision operations for image manipulation and preprocessing
- **PIL (Pillow)** - Python Imaging Library for basic image operations and format handling
- **scikit-image** - Advanced image processing algorithms including feature detection and geometric transformations
- **pdf2image** - PDF to image conversion utility for handling PDF documents

### OCR Engine
- **pytesseract** - Python wrapper for Google's Tesseract OCR engine, provides the core text recognition capabilities

### Standard Libraries
- **pathlib** - Modern path handling for cross-platform file operations
- **json** - Data serialization for structured output
- **re** - Regular expression engine for pattern matching and data extraction
- **numpy** - Numerical computing support for image array operations

### System Requirements
- **Tesseract OCR** - Must be installed as system dependency for pytesseract to function
- **Poppler** - Required by pdf2image for PDF processing capabilities