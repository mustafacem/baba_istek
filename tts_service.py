from gtts import gTTS
import os
import pygame
import time

def speak_text(text, lang='tr'):
    """
    Converts text to speech using gTTS and plays it.
    
    Args:
        text (str): Text to speak.
        lang (str): Language code (default 'tr' for Turkish).
    """
    if not text:
        return

    try:
        # Create TTS object
        tts = gTTS(text=text, lang=lang, slow=False)
        
        # Save to a temporary file
        filename = "response.mp3"
        tts.save(filename)
        
        # Initialize pygame mixer
        pygame.mixer.init()
        pygame.mixer.music.load(filename)
        pygame.mixer.music.play()
        
        # Wait for playback to finish
        while pygame.mixer.music.get_busy():
            pygame.time.Clock().tick(10)
            
        # Clean up
        pygame.mixer.quit()
        if os.path.exists(filename):
            os.remove(filename)
            
    except Exception as e:
        print(f"Error in TTS: {e}")

if __name__ == "__main__":
    speak_text("Merhaba, ben Nova Bank asistanıyım. Size nasıl yardımcı olabilirim?")
