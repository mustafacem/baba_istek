import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline, BitsAndBytesConfig
import os
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# Initialize the model and processor
device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

model_id = "openai/whisper-large-v3-turbo"

print(f"Loading local Whisper model: {model_id} on {device} with 4-bit quantization...")

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch_dtype,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    llm_int8_enable_fp32_cpu_offload=True
)

model = AutoModelForSpeechSeq2Seq.from_pretrained(
    model_id, 
    quantization_config=quantization_config,
    low_cpu_mem_usage=True, 
    use_safetensors=True,
    device_map="auto"
)
model.generation_config.forced_decoder_ids = None # Fix for "forced_decoder_ids" warning
# model.to(device) # Quantized models are automatically dispatched, explicit .to(device) not needed or sensitive

processor = AutoProcessor.from_pretrained(model_id)

pipe = pipeline(
    "automatic-speech-recognition",
    model=model,
    tokenizer=processor.tokenizer,
    feature_extractor=processor.feature_extractor,
    torch_dtype=torch_dtype,
)

def transcribe_audio(audio_file_path):
    """
    Transcribes audio file to text locally using whisper-large-v3-turbo (4-bit quantized).
    
    Args:
        audio_file_path (str): Path to the audio file.
        
    Returns:
        str: Transcribed text.
    """
    if not os.path.exists(audio_file_path):
        raise FileNotFoundError(f"Audio file not found: {audio_file_path}")

    try:
        # Set generate_kwargs for Turkish language
        generate_kwargs = {"language": "turkish", "task": "transcribe"}
        
        result = pipe(audio_file_path, generate_kwargs=generate_kwargs)
        return result["text"].strip()
    except Exception as e:
        print(f"Error during local transcription: {e}")
        return None

if __name__ == "__main__":
    # Test the local STT service
    test_file = "input.wav" 
    if os.path.exists(test_file):
        text = transcribe_audio(test_file)
        print(f"Local Transcription: {text}")
    else:
        print(f"No {test_file} found to test local transcription.")
