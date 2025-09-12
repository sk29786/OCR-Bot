"""
Advanced OCR Application with Image Preprocessing and Structured Data Extraction

This application demonstrates sophisticated OCR capabilities including:
- Multi-format file support (JPG, PNG, PDF)
- Advanced image preprocessing (grayscale, thresholding, deskewing, denoising)
- Structured data extraction (emails, phone numbers, dates, prices, URLs)
- JSON output and formatted console display
- Batch processing of multiple files

USAGE INSTRUCTIONS:
1. Create a folder called 'input_files' in the same directory as this script
2. Place your image files (JPG, PNG) or PDF files in the 'input_files' folder
3. Run: python advanced_ocr.py
4. Results will be:
   - Displayed in the console with formatted output
   - Saved as JSON files in 'output_results' folder (one per input file)

SAMPLE TEST FILES:
- Try with business cards, receipts, documents, or screenshots containing text
- Best results with clear, high-contrast text
- PDF files are automatically converted to images for processing
"""

import os
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

# Image processing libraries
import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from skimage import filters, morphology, transform
from skimage.feature import canny
from skimage.transform import hough_line, hough_line_peaks
import pdf2image

# OCR library
import pytesseract


class AdvancedOCR:
    """Advanced OCR processor with image preprocessing and structured data extraction."""
    
    def __init__(self):
        """Initialize the OCR processor with regex patterns for data extraction."""
        self.output_dir = Path("output_results")
        self.output_dir.mkdir(exist_ok=True)
        
        # Regex patterns for structured data extraction
        self.patterns = {
            'emails': re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'),
            'phone_numbers': re.compile(r'(?:\+?1[-.\s]?)?\(?([0-9]{3})\)?[-.\s]?([0-9]{3})[-.\s]?([0-9]{4})(?:\s?(?:ext|x|extension)\.?\s?(\d+))?'),
            'us_dates': re.compile(r'\b(?:0?[1-9]|1[0-2])[/-](?:0?[1-9]|[12]\d|3[01])[/-](?:19|20)?\d{2}\b'),
            'eu_dates': re.compile(r'\b(?:0?[1-9]|[12]\d|3[01])[/-](?:0?[1-9]|1[0-2])[/-](?:19|20)?\d{2}\b'),
            'prices_usd': re.compile(r'\$\s*(?:(?:\d{1,3}(?:,\d{3})*)|(?:\d+))(?:\.\d{2})?'),
            'prices_gbp': re.compile(r'£\s*(?:(?:\d{1,3}(?:,\d{3})*)|(?:\d+))(?:\.\d{2})?'),
            'prices_eur': re.compile(r'€\s*(?:(?:\d{1,3}(?:,\d{3})*)|(?:\d+))(?:\.\d{2})?'),
            'urls': re.compile(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+|www\.(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+')
        }
    
    def convert_to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """Convert image to grayscale for better OCR processing."""
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image
    
    def apply_thresholding(self, image: np.ndarray) -> np.ndarray:
        """Apply adaptive thresholding to improve text contrast."""
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(image, (5, 5), 0)
        
        # Apply adaptive threshold
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        return thresh
    
    def deskew_image(self, image: np.ndarray) -> np.ndarray:
        """Detect and correct image skew using Hough line detection."""
        try:
            # Edge detection
            edges = canny(image)
            
            # Hough line detection
            tested_angles = np.linspace(-np.pi / 2, np.pi / 2, 360, endpoint=False)
            h, theta, d = hough_line(edges, theta=tested_angles)
            
            # Find peaks in Hough space
            hough_peaks = hough_line_peaks(h, theta, d, num_peaks=20)
            
            if len(hough_peaks[1]) > 0:
                # Calculate the most common angle
                angles = hough_peaks[1]
                angle_deg = np.rad2deg(np.median(angles))
                
                # Correct the angle (convert to rotation needed)
                if angle_deg > 45:
                    angle_deg = angle_deg - 90
                elif angle_deg < -45:
                    angle_deg = angle_deg + 90
                
                # Only apply correction if angle is significant
                if abs(angle_deg) > 0.5:
                    # Rotate the image
                    rotated = transform.rotate(image, angle_deg, resize=True, preserve_range=True)
                    return rotated.astype(np.uint8)
            
            return image
        except:
            # If deskewing fails, return original image
            return image
    
    def denoise_and_sharpen(self, image: np.ndarray) -> np.ndarray:
        """Apply denoising and sharpening to improve text clarity."""
        # Convert to PIL Image for additional processing
        pil_image = Image.fromarray(image)
        
        # Apply median filter to remove noise
        denoised = pil_image.filter(ImageFilter.MedianFilter(size=3))
        
        # Enhance sharpness
        enhancer = ImageEnhance.Sharpness(denoised)
        sharpened = enhancer.enhance(1.5)
        
        # Enhance contrast
        contrast_enhancer = ImageEnhance.Contrast(sharpened)
        enhanced = contrast_enhancer.enhance(1.2)
        
        return np.array(enhanced)
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Apply comprehensive image preprocessing pipeline."""
        print("    - Converting to grayscale...")
        gray = self.convert_to_grayscale(image)
        
        print("    - Applying thresholding...")
        thresh = self.apply_thresholding(gray)
        
        print("    - Deskewing image...")
        deskewed = self.deskew_image(thresh)
        
        print("    - Denoising and sharpening...")
        processed = self.denoise_and_sharpen(deskewed)
        
        return processed
    
    def extract_text_from_image(self, image: np.ndarray) -> str:
        """Extract text from preprocessed image using pytesseract."""
        try:
            # Configure tesseract for better accuracy (including currency symbols)
            custom_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!@#$%^&*()_+-=[]{}|;:,.<>?/~`£€ '
            
            # Extract text
            text = pytesseract.image_to_string(image, config=custom_config)
            return text.strip()
        except Exception as e:
            print(f"    Error during OCR: {e}")
            return ""
    
    def extract_structured_data(self, text: str) -> Dict[str, List[str]]:
        """Extract structured information from OCR text using regex patterns."""
        extracted_data = {}
        
        for data_type, pattern in self.patterns.items():
            matches = pattern.findall(text)
            if data_type == 'phone_numbers':
                # Format phone numbers properly
                formatted_numbers = []
                for match in matches:
                    if isinstance(match, tuple):
                        # Handle phone number tuple format
                        number = f"({match[0]}) {match[1]}-{match[2]}"
                        if match[3]:  # Extension exists
                            number += f" ext. {match[3]}"
                        formatted_numbers.append(number)
                    else:
                        formatted_numbers.append(match)
                extracted_data[data_type] = list(set(formatted_numbers))
            else:
                extracted_data[data_type] = list(set(matches))
        
        return extracted_data
    
    def load_image_file(self, file_path: Path) -> np.ndarray:
        """Load image file and convert to numpy array."""
        try:
            image = cv2.imread(str(file_path))
            if image is None:
                raise ValueError(f"Could not load image: {file_path}")
            return image
        except Exception as e:
            raise ValueError(f"Error loading image {file_path}: {e}")
    
    def load_pdf_file(self, file_path: Path) -> List[np.ndarray]:
        """Convert PDF to images and return as list of numpy arrays."""
        try:
            # Convert PDF to images
            images = pdf2image.convert_from_path(str(file_path), dpi=300)
            
            # Convert PIL images to numpy arrays
            numpy_images = []
            for img in images:
                # Convert RGB to BGR for OpenCV compatibility
                numpy_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
                numpy_images.append(numpy_img)
            
            return numpy_images
        except Exception as e:
            raise ValueError(f"Error loading PDF {file_path}: {e}")
    
    def process_single_file(self, file_path: Path) -> Dict[str, Any]:
        """Process a single file and return OCR results."""
        print(f"\nProcessing: {file_path.name}")
        
        results = {
            'filename': file_path.name,
            'file_type': file_path.suffix.lower(),
            'pages': []
        }
        
        try:
            # Load file based on type
            if file_path.suffix.lower() == '.pdf':
                images = self.load_pdf_file(file_path)
                print(f"  PDF converted to {len(images)} page(s)")
            else:
                images = [self.load_image_file(file_path)]
                print("  Image loaded successfully")
            
            # Process each page/image
            for i, image in enumerate(images, 1):
                print(f"  Processing page {i}/{len(images)}...")
                
                # Preprocess image
                processed_image = self.preprocess_image(image)
                
                # Extract text
                print("    - Extracting text with OCR...")
                text = self.extract_text_from_image(processed_image)
                
                # Extract structured data
                print("    - Extracting structured data...")
                structured_data = self.extract_structured_data(text)
                
                page_result = {
                    'page_number': i,
                    'raw_text': text,
                    'structured_data': structured_data,
                    'text_length': len(text),
                    'data_found': any(len(v) > 0 for v in structured_data.values())
                }
                
                results['pages'].append(page_result)
                
                print(f"    - Extracted {len(text)} characters")
                data_count = sum(len(v) for v in structured_data.values())
                print(f"    - Found {data_count} structured data items")
        
        except Exception as e:
            print(f"  Error processing {file_path.name}: {e}")
            results['error'] = str(e)
        
        return results
    
    def save_results_to_json(self, results: Dict[str, Any], output_filename: str):
        """Save processing results to JSON file."""
        output_path = self.output_dir / f"{output_filename}.json"
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"  Results saved to: {output_path}")
        except Exception as e:
            print(f"  Error saving results: {e}")
    
    def format_console_output(self, results: Dict[str, Any]):
        """Display results in formatted console output."""
        print(f"\n{'='*60}")
        print(f"RESULTS FOR: {results['filename']}")
        print(f"{'='*60}")
        
        if 'error' in results:
            print(f"❌ ERROR: {results['error']}")
            return
        
        total_text_length = sum(page['text_length'] for page in results['pages'])
        total_structured_items = sum(
            sum(len(v) for v in page['structured_data'].values()) 
            for page in results['pages']
        )
        
        print(f"📄 File Type: {results['file_type'].upper()}")
        print(f"📃 Pages: {len(results['pages'])}")
        print(f"📝 Total Text Length: {total_text_length} characters")
        print(f"🔍 Structured Data Items: {total_structured_items}")
        
        for page in results['pages']:
            if len(results['pages']) > 1:
                print(f"\n--- PAGE {page['page_number']} ---")
            
            # Show first 200 characters of extracted text
            if page['raw_text']:
                preview = page['raw_text'][:200]
                if len(page['raw_text']) > 200:
                    preview += "..."
                print(f"\n📖 Text Preview:\n{preview}")
            
            # Show structured data
            structured = page['structured_data']
            if any(len(v) > 0 for v in structured.values()):
                print(f"\n🔍 Structured Data Found:")
                
                if structured['emails']:
                    print(f"  📧 Emails: {', '.join(structured['emails'])}")
                
                if structured['phone_numbers']:
                    print(f"  📞 Phone Numbers: {', '.join(structured['phone_numbers'])}")
                
                if structured['us_dates'] or structured['eu_dates']:
                    all_dates = structured['us_dates'] + structured['eu_dates']
                    print(f"  📅 Dates: {', '.join(all_dates)}")
                
                all_prices = structured['prices_usd'] + structured['prices_gbp'] + structured['prices_eur']
                if all_prices:
                    print(f"  💰 Prices: {', '.join(all_prices)}")
                
                if structured['urls']:
                    print(f"  🌐 URLs: {', '.join(structured['urls'])}")
            else:
                print("\n🔍 No structured data found in this page")
    
    def process_batch(self, input_dir: Path) -> List[Dict[str, Any]]:
        """Process all supported files in the input directory."""
        supported_extensions = {'.jpg', '.jpeg', '.png', '.pdf'}
        
        if not input_dir.exists():
            print(f"❌ Input directory '{input_dir}' does not exist!")
            print("📁 Please create the 'input_files' folder and add your images/PDFs")
            return []
        
        # Find all supported files
        files = [
            f for f in input_dir.iterdir() 
            if f.is_file() and f.suffix.lower() in supported_extensions
        ]
        
        if not files:
            print(f"❌ No supported files found in '{input_dir}'")
            print(f"📄 Supported formats: {', '.join(supported_extensions)}")
            return []
        
        print(f"🚀 Found {len(files)} file(s) to process")
        print(f"📁 Input directory: {input_dir}")
        print(f"📁 Output directory: {self.output_dir}")
        
        all_results = []
        
        for file_path in files:
            # Process the file
            results = self.process_single_file(file_path)
            all_results.append(results)
            
            # Save to JSON
            output_filename = file_path.stem
            self.save_results_to_json(results, output_filename)
            
            # Display formatted results
            self.format_console_output(results)
        
        return all_results


def main():
    """Main function to run the Advanced OCR application."""
    print("🔍 Advanced OCR Application with Image Preprocessing")
    print("=" * 60)
    print("Features:")
    print("  • Multi-format support (JPG, PNG, PDF)")
    print("  • Advanced image preprocessing")
    print("  • Structured data extraction")
    print("  • JSON output and console display")
    print("  • Batch processing")
    print("=" * 60)
    
    # Initialize OCR processor
    ocr_processor = AdvancedOCR()
    
    # Define input directory
    input_dir = Path("input_files")
    
    # Process all files in batch
    results = ocr_processor.process_batch(input_dir)
    
    # Summary
    if results:
        total_files = len(results)
        successful_files = len([r for r in results if 'error' not in r])
        failed_files = total_files - successful_files
        
        print(f"\n{'='*60}")
        print(f"📊 PROCESSING SUMMARY")
        print(f"{'='*60}")
        print(f"✅ Successfully processed: {successful_files}/{total_files} files")
        if failed_files > 0:
            print(f"❌ Failed to process: {failed_files}/{total_files} files")
        print(f"📁 Results saved in: {ocr_processor.output_dir}")
        print("\n🎉 Processing complete!")
    else:
        print("\n📝 GETTING STARTED:")
        print("1. Create a folder called 'input_files'")
        print("2. Add your image files (JPG, PNG) or PDF files")
        print("3. Run this script again")
        print("\n💡 TIP: Try with business cards, receipts, or documents for best results!")


if __name__ == "__main__":
    main()