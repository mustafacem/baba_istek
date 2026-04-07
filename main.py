import os
import time
from audio_recorder import record_audio
from stt_service import transcribe_audio
from llm_service import get_llm_response
from dotenv import load_dotenv

from tts_service import speak_text

def main():
    print("--- nova Bank Çağrı Merkezi Asistanı ---")
    
    # Ensure .env is loaded
    load_dotenv()
    
    # Check for API keys
    if not os.getenv("OPENAI_API_KEY") or not os.getenv("OPENROUTER_API_KEY"):
        print("Hata: API anahtarları bulunamadı.")
        print("Lütfen .env dosyasında OPENAI_API_KEY ve OPENROUTER_API_KEY tanımlandığından emin olun.")
        return

    print("Çıkmak için Ctrl+C'ye basın.")

    # Initialize conversation history with robust system prompt
    system_prompt = """nova Bank adında bir banka için yardımcı ve profesyonel bir müşteri hizmetleri temsilcisisiniz.
    Girdileriniz bir ses-metin (STT) sisteminden gelmektedir, bu nedenle yazım hataları veya anlamsız kelimeler olabilir.
    Kullanıcının niyetini anlamak için bağlamı kullanın. Hatalı olsa bile en mantıklı tahmini yapın.
    Müşterilere hesapları, işlemleri, faiz oranları ve diğer bankacılık hizmetleri ile ilgili sorularında yardımcı olursunuz.
    Kısa, nazik ve yardımsever olun."""

    history = [
        {"role": "system", "content": system_prompt}
    ]
    
    # Welcome message with TTS
    welcome_msg = "Merhaba, ben Nova Bank asistanıyım. Size nasıl yardımcı olabilirim?"
    print(f"Asistan: {welcome_msg}")
    speak_text(welcome_msg)
    
    while True:
        try:
            # Removed manual input start
            # audio_recorder.record_audio now blocks until it finishes a recording session (Wait for voice -> Record -> Stop on Silence)
            audio_file = record_audio()
        except KeyboardInterrupt:
            break
            
        if not audio_file:
            continue

        print(f"Ses kaydedildi: {audio_file}")
        
        print("Çevriliyor...")
        user_text = transcribe_audio(audio_file)
        
        if user_text:
            print(f"Kullanıcı dedi ki: {user_text}")
            
            # Filter hallucinations - improved logic
            # Hallucinations often happen in silence or noise
            # Common patterns: "Altyazı M.K.", "Altyazı", single weird words
            forbidden_phrases = ["Altyazı M.K.", "Altyazı MK"] 
            if any(phrase in user_text for phrase in forbidden_phrases):
                print("Hata: Ses anlaşılamadı (Hallüsinasyon). Lütfen tekrar konuşun.")
                # Optional: play a prompt
                # speak_text("Anlayamadım, lütfen tekrar söyleyin.")
                continue

            # Add user input to history
            history.append({"role": "user", "content": user_text})
            
            print("Asistan düşünüyor...")
            response = get_llm_response(history)
            
            print("\nAsistan Cevabı:")
            print(response)
            
            # Speak response
            speak_text(response)
            
            # Add agent response to history
            history.append({"role": "assistant", "content": response})
        else:
            print("Ses çevrilemedi.")

        # Optional: cleanup
        # if os.path.exists(audio_file):
        #     os.remove(audio_file)

if __name__ == "__main__":
    main()
