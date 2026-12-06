# import chainlit as cl
# import torch
# from PIL import Image
# import io
# import time
# import os
# import asyncio
# import sys
# from transformers import LlavaForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
# from peft import PeftModel, PeftConfig

# class OptimizedBacterialAnalyzer:
#     def __init__(self, peft_model_path: str, base_model_path: str = None):
#         self.device = "cuda" if torch.cuda.is_available() else "cpu"
#         self.quantization_method = "None"
        
#         print(f"[INIT] Using device: {self.device}", flush=True)
#         sys.stdout.flush()
        
#         try:
#             print("[INIT] Loading PEFT config...", flush=True)
#             peft_config = PeftConfig.from_pretrained(peft_model_path)
            
#             if base_model_path and os.path.exists(base_model_path):
#                 base_model_name = base_model_path
#                 print(f"[INIT] Using local base model: {base_model_name}", flush=True)
#             else:
#                 base_model_name = peft_config.base_model_name_or_path
#                 print(f"[INIT] Using base model from config: {base_model_name}", flush=True)
            
#             quantization_methods = [
#                 ("4-bit", self._get_4bit_config()),
#                 ("8-bit", self._get_8bit_config()),
#                 ("16-bit", None)
#             ]
            
#             base_model_loaded = False
#             for method_name, q_config in quantization_methods:
#                 if base_model_loaded:
#                     break
                    
#                 try:
#                     print(f"[INIT] Attempting {method_name} quantization...", flush=True)
#                     sys.stdout.flush()
                    
#                     if q_config:
#                         self.model = LlavaForConditionalGeneration.from_pretrained(
#                             base_model_name,
#                             quantization_config=q_config,
#                             device_map="auto",
#                             torch_dtype=torch.float16,
#                             low_cpu_mem_usage=True,
#                             local_files_only=True
#                         )
#                     else:
#                         self.model = LlavaForConditionalGeneration.from_pretrained(
#                             base_model_name,
#                             device_map="auto",
#                             torch_dtype=torch.float16,
#                             low_cpu_mem_usage=True,
#                             local_files_only=True
#                         )
                    
#                     self.quantization_method = method_name
#                     print(f"[INIT] SUCCESS: Loaded with {method_name}", flush=True)
#                     sys.stdout.flush()
#                     base_model_loaded = True
#                     break
                    
#                 except Exception as e:
#                     print(f"[INIT] FAILED {method_name}: {str(e)}", flush=True)
#                     sys.stdout.flush()
#                     continue
            
#             if not base_model_loaded:
#                 raise Exception("All model loading attempts failed")
            
#             print("[INIT] Loading PEFT adapter...", flush=True)
#             sys.stdout.flush()
#             self.model = PeftModel.from_pretrained(self.model, peft_model_path)
#             print("[INIT] PEFT adapter loaded", flush=True)
            
#             print("[INIT] Loading processor...", flush=True)
#             sys.stdout.flush()
#             try:
#                 self.processor = AutoProcessor.from_pretrained(base_model_name, local_files_only=True)
#                 print("[INIT] Processor loaded from local base model", flush=True)
#             except:
#                 self.processor = AutoProcessor.from_pretrained(peft_model_path)
#                 print("[INIT] Processor loaded from PEFT model", flush=True)
            
#             print(f"[INIT] COMPLETE - Quantization: {self.quantization_method}", flush=True)
#             sys.stdout.flush()
            
#         except Exception as e:
#             print(f"[INIT] FATAL ERROR: {e}", flush=True)
#             import traceback
#             traceback.print_exc()
#             sys.stdout.flush()
#             raise

#     def _get_4bit_config(self):
#         try:
#             return BitsAndBytesConfig(
#                 load_in_4bit=True,
#                 bnb_4bit_compute_dtype=torch.float16,
#                 bnb_4bit_quant_type="nf4",
#                 bnb_4bit_use_double_quant=True,
#             )
#         except Exception as e:
#             print(f"[CONFIG] 4-bit config error: {e}", flush=True)
#             return None

#     def _get_8bit_config(self):
#         try:
#             return BitsAndBytesConfig(
#                 load_in_8bit=True,
#                 bnb_8bit_compute_dtype=torch.float16,
#             )
#         except Exception as e:
#             print(f"[CONFIG] 8-bit config error: {e}", flush=True)
#             return None

#     def analyze_image(self, image: Image.Image, question: str) -> str:
#         print("\n" + "="*60, flush=True)
#         print("[ANALYZE] Starting image analysis", flush=True)
#         print(f"[ANALYZE] Image size: {image.size}, mode: {image.mode}", flush=True)
#         print(f"[ANALYZE] Question: {question}", flush=True)
#         sys.stdout.flush()
        
#         try:
#             print("[ANALYZE] Step 1: Converting to RGB...", flush=True)
#             sys.stdout.flush()
#             image = image.convert('RGB')
#             print(f"[ANALYZE] Step 1 OK - Image mode: {image.mode}", flush=True)
            
#             if max(image.size) > 768:
#                 print(f"[ANALYZE] Resizing from {image.size} to 768x768", flush=True)
#                 sys.stdout.flush()
#                 image = image.resize((768, 768))
            
#             print("[ANALYZE] Step 2: Creating conversation structure...", flush=True)
#             sys.stdout.flush()
#             conversation = [
#                 {
#                     "role": "user",
#                     "content": [
#                         {"type": "image"},
#                         {"type": "text", "text": question}
#                     ]
#                 }
#             ]
#             print("[ANALYZE] Step 2 OK", flush=True)
            
#             print("[ANALYZE] Step 3: Applying chat template...", flush=True)
#             sys.stdout.flush()
#             prompt = self.processor.apply_chat_template(conversation, add_generation_prompt=True)
#             print(f"[ANALYZE] Step 3 OK - Prompt length: {len(prompt)}", flush=True)
#             sys.stdout.flush()
            
#             print("[ANALYZE] Step 4: Processing inputs...", flush=True)
#             sys.stdout.flush()
#             inputs = self.processor(
#                 text=prompt,
#                 images=image,
#                 return_tensors="pt"
#             )
#             print(f"[ANALYZE] Step 4 OK - Input keys: {list(inputs.keys())}", flush=True)
#             for k, v in inputs.items():
#                 print(f"        {k}: shape {v.shape}", flush=True)
#             sys.stdout.flush()
            
#             print(f"[ANALYZE] Step 5: Moving inputs to {self.device}...", flush=True)
#             sys.stdout.flush()
#             inputs = inputs.to(self.device)
#             print(f"[ANALYZE] Step 5 OK", flush=True)
#             sys.stdout.flush()
            
#             print("[ANALYZE] Step 6: Checking model state...", flush=True)
#             sys.stdout.flush()
#             model_device = next(self.model.parameters()).device
#             print(f"[ANALYZE] Model device: {model_device}", flush=True)
#             print(f"[ANALYZE] Model dtype: {next(self.model.parameters()).dtype}", flush=True)
#             sys.stdout.flush()
            
#             print("[ANALYZE] Step 7: Starting generation...", flush=True)
#             print("[ANALYZE] This may take a while...", flush=True)
#             sys.stdout.flush()
            
#             with torch.no_grad():
#                 print("[ANALYZE] Entered no_grad context", flush=True)
#                 sys.stdout.flush()
                
#                 output = self.model.generate(
#                     **inputs,
#                     max_new_tokens=300,
#                     do_sample=False,
#                     temperature=0.1,
#                     pad_token_id=self.processor.tokenizer.eos_token_id,
#                     num_beams=3,
#                     early_stopping=True
#                 )
                
#                 print("[ANALYZE] Generation returned", flush=True)
#                 sys.stdout.flush()
            
#             print(f"[ANALYZE] Step 7 OK - Output shape: {output.shape}", flush=True)
#             sys.stdout.flush()
            
#             print("[ANALYZE] Step 8: Decoding response...", flush=True)
#             sys.stdout.flush()
#             response = self.processor.decode(output[0], skip_special_tokens=True, clean_up_tokenization_spaces=False)
#             print(f"[ANALYZE] Step 8 OK - Response length: {len(response)}", flush=True)
#             print(f"[ANALYZE] Response preview: {response[:300]}...", flush=True)
#             sys.stdout.flush()
            
#             print("[ANALYZE] Step 9: Extracting assistant response...", flush=True)
#             sys.stdout.flush()
#             if "ASSISTANT:" in response:
#                 assistant_response = response.split("ASSISTANT:")[-1].strip()
#                 print(f"[ANALYZE] Extracted assistant response (length {len(assistant_response)})", flush=True)
#             else:
#                 assistant_response = response
#                 print("[ANALYZE] No ASSISTANT: tag found, using full response", flush=True)
#             sys.stdout.flush()
            
#             print("[ANALYZE] Step 10: Cleaning up memory...", flush=True)
#             sys.stdout.flush()
#             del inputs, output
#             if torch.cuda.is_available():
#                 torch.cuda.empty_cache()
#             print("[ANALYZE] Step 10 OK", flush=True)
            
#             print("[ANALYZE] SUCCESS - Analysis complete!", flush=True)
#             print("="*60 + "\n", flush=True)
#             sys.stdout.flush()
#             return assistant_response
                
#         except Exception as e:
#             print(f"\n[ANALYZE] CRITICAL ERROR: {str(e)}", flush=True)
#             import traceback
#             traceback.print_exc()
#             print("="*60 + "\n", flush=True)
#             sys.stdout.flush()
#             return f"Error analyzing image: {str(e)}"

# analyzer = None

# @cl.on_chat_start
# async def main():
#     global analyzer
    
#     print("\n" + "="*60, flush=True)
#     print("[CHAT_START] Initializing chat session", flush=True)
#     sys.stdout.flush()
    
#     await cl.Message(content="Bacterial Colony Analysis Assistant\n\nInitializing model...").send()
    
#     try:
#         LOCAL_BASE_MODEL_PATH = "/home/awais/Bacterial_Colonies/llava-base-model"
#         PEFT_MODEL_PATH = "/home/awais/Bacterial_Colonies/LlaVA_fine_tuned"
        
#         if not os.path.exists(LOCAL_BASE_MODEL_PATH):
#             print(f"[CHAT_START] Warning: Local model not found at {LOCAL_BASE_MODEL_PATH}", flush=True)
#             await cl.Message(content=f"Warning: Local model not found at {LOCAL_BASE_MODEL_PATH}").send()
#             LOCAL_BASE_MODEL_PATH = None
        
#         print("[CHAT_START] Creating analyzer instance...", flush=True)
#         sys.stdout.flush()
#         analyzer = OptimizedBacterialAnalyzer(
#             peft_model_path=PEFT_MODEL_PATH,
#             base_model_path=LOCAL_BASE_MODEL_PATH
#         )
        
#         print("[CHAT_START] Analyzer created successfully", flush=True)
#         sys.stdout.flush()
#         await cl.Message(content=f"✅ Model ready! Quantization: {analyzer.quantization_method}\n\nUpload images and ask questions.").send()
        
#     except Exception as e:
#         print(f"[CHAT_START] ERROR: {str(e)}", flush=True)
#         import traceback
#         traceback.print_exc()
#         sys.stdout.flush()
#         await cl.Message(content=f"❌ Error initializing: {str(e)}").send()

# async def load_image_from_element(element) -> Image.Image:
#     """Load image from Chainlit element."""
#     print(f"[LOAD_IMAGE] Processing element: {element.name}", flush=True)
#     print(f"[LOAD_IMAGE] Path: {element.path}", flush=True)
#     sys.stdout.flush()
    
#     try:
#         if not os.path.exists(element.path):
#             raise FileNotFoundError(f"File not found: {element.path}")
        
#         print(f"[LOAD_IMAGE] File exists, size: {os.path.getsize(element.path)} bytes", flush=True)
#         sys.stdout.flush()
        
#         with open(element.path, 'rb') as f:
#             image_data = f.read()
        
#         print(f"[LOAD_IMAGE] Read {len(image_data)} bytes", flush=True)
#         sys.stdout.flush()
        
#         image = Image.open(io.BytesIO(image_data))
#         print(f"[LOAD_IMAGE] ✓ Image loaded: {image.size}, mode: {image.mode}", flush=True)
#         sys.stdout.flush()
        
#         return image
        
#     except Exception as e:
#         print(f"[LOAD_IMAGE] ✗ ERROR: {str(e)}", flush=True)
#         import traceback
#         traceback.print_exc()
#         sys.stdout.flush()
#         raise

# @cl.on_message
# async def handle_message(message: cl.Message):
#     global analyzer
    
#     print(f"\n[MESSAGE] Received message", flush=True)
#     print(f"[MESSAGE] Content: {message.content}", flush=True)
#     print(f"[MESSAGE] Elements: {len(message.elements) if message.elements else 0}", flush=True)
#     sys.stdout.flush()
    
#     if analyzer is None:
#         print("[MESSAGE] Analyzer is None", flush=True)
#         sys.stdout.flush()
#         await cl.Message(content="⚠️ Analyzer is not initialized.").send()
#         return
    
#     if not message.elements:
#         print("[MESSAGE] No elements", flush=True)
#         sys.stdout.flush()
#         await cl.Message(content="📤 Please upload images.").send()
#         return
    
#     print("[MESSAGE] Loading images...", flush=True)
#     sys.stdout.flush()
#     images = []
    
#     for idx, element in enumerate(message.elements):
#         print(f"\n[MESSAGE] Processing element {idx+1}/{len(message.elements)}", flush=True)
#         sys.stdout.flush()
        
#         try:
#             image = await load_image_from_element(element)
#             if image.mode != 'RGB':
#                 image = image.convert('RGB')
#             images.append((element.name, image))
#             print(f"[MESSAGE] ✓ Loaded: {element.name}", flush=True)
#             sys.stdout.flush()
            
#         except Exception as e:
#             print(f"[MESSAGE] ✗ Failed to load: {str(e)}", flush=True)
#             sys.stdout.flush()
#             await cl.Message(content=f"❌ Error loading {element.name}").send()
#             continue
    
#     if not images:
#         print("[MESSAGE] No valid images", flush=True)
#         sys.stdout.flush()
#         await cl.Message(content="❌ No valid images.").send()
#         return
    
#     question = message.content.strip()
#     if not question:
#         question = "Analyze this bacterial colony image in detail."
    
#     print(f"[MESSAGE] Question: {question}", flush=True)
#     print(f"[MESSAGE] Processing {len(images)} image(s)", flush=True)
#     sys.stdout.flush()
    
#     for i, (img_name, image) in enumerate(images):
#         print(f"\n[MESSAGE] Image {i+1}/{len(images)}: {img_name}", flush=True)
#         sys.stdout.flush()
        
#         msg = await cl.Message(content=f"🔄 Analyzing: {img_name}...").send()
        
#         try:
#             start_time = time.time()
#             print(f"[MESSAGE] Calling analyzer...", flush=True)
#             sys.stdout.flush()
            
#             loop = asyncio.get_event_loop()
#             analysis_result = await loop.run_in_executor(
#                 None, 
#                 analyzer.analyze_image, 
#                 image, 
#                 question
#             )
            
#             inference_time = time.time() - start_time
            
#             print(f"[MESSAGE] ✓ Analysis complete: {inference_time:.2f}s", flush=True)
#             print(f"[MESSAGE] Result length: {len(analysis_result)}", flush=True)
#             sys.stdout.flush()
            
#             response = f"**{img_name}**\n\n{analysis_result}\n\n⏱️ {inference_time:.2f}s"
            
#             await msg.remove()
#             await cl.Message(content=response).send()
            
#         except Exception as e:
#             print(f"[MESSAGE] ✗ Analysis error: {str(e)}", flush=True)
#             import traceback
#             traceback.print_exc()
#             sys.stdout.flush()
            
#             await msg.remove()
#             await cl.Message(content=f"❌ Error: {str(e)}").send()

# if __name__ == "__main__":
#     print("="*60)
#     print("Starting Bacterial Colony Analysis Application")
#     print("="*60, flush=True)
#     sys.stdout.flush()




import chainlit as cl
from PIL import Image
import io
import os

@cl.on_chat_start
async def main():
    await cl.Message(content="✅ Ready. Upload an image to test loading.").send()

@cl.on_message
async def handle_message(message: cl.Message):
    print("\n" + "="*60)
    print("[TEST] Message received")
    print(f"[TEST] Elements: {len(message.elements) if message.elements else 0}")
    
    if not message.elements:
        await cl.Message(content="No image uploaded").send()
        return
    
    for idx, element in enumerate(message.elements):
        print(f"\n[TEST] Element {idx}:")
        print(f"  Name: {element.name}")
        print(f"  Type: {element.type}")
        print(f"  MIME: {element.mime}")
        print(f"  Path: {element.path}")
        print(f"  Content: {element.content}")
        print(f"  Path exists: {os.path.exists(element.path)}")
        
        if os.path.exists(element.path):
            file_size = os.path.getsize(element.path)
            print(f"  File size: {file_size} bytes")
            
            try:
                # Try loading
                with open(element.path, 'rb') as f:
                    data = f.read()
                print(f"  Read: {len(data)} bytes ✓")
                
                # Try opening as image
                img = Image.open(io.BytesIO(data))
                print(f"  Image: {img.size}, {img.mode} ✓")
                
                await cl.Message(content=f"✅ Successfully loaded: {element.name}\n\nSize: {img.size}\nMode: {img.mode}").send()
                
            except Exception as e:
                print(f"  Error: {e}")
                await cl.Message(content=f"❌ Error loading: {e}").send()
    
    print("="*60 + "\n")

if __name__ == "__main__":
    print("Test started - upload an image")