import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wav
import os

def record_audio(threshold=0.03, silence_duration=1.5, sample_rate=16000, output_filename="input.wav"):
    """
    Records audio using Voice Activity Detection (VAD).
    Starts recording when sound > threshold.
    Stops when silence lasts for silence_duration.
    
    Args:
        threshold (float): RMS amplitude threshold to trigger recording (0.0 to 1.0).
        silence_duration (float): Seconds of silence to wait before stopping.
        sample_rate (int): Sampling rate (Hz).
        output_filename (str): Output file path.
        
    Returns:
        str: Absolute path to the recorded audio file.
    """
    print("Dinleniyor... (Konuşmaya başlayın)")
    
    buffers = []
    recording = False
    silent_chunks = 0
    chunk_size = 1024
    
    # Calculate how many silent chunks correspond to silence_duration
    # silence_duration * sample_rate / chunk_size
    silence_limit = int(silence_duration * sample_rate / chunk_size)
    
    try:
        with sd.InputStream(samplerate=sample_rate, channels=1, callback=None, blocksize=chunk_size, dtype='float32') as stream:
            while True:
                indata, overflowed = stream.read(chunk_size)
                
                # Calculate RMS (Root Mean Square) amplitude
                rms = np.sqrt(np.mean(indata**2))
                
                if not recording:
                    # Waiting for voice
                    if rms > threshold:
                        print("Ses algılandı, kayıt başladı... (Voice detected)")
                        recording = True
                        buffers.append(indata)
                        silent_chunks = 0
                else:
                    # Recording
                    buffers.append(indata)
                    
                    if rms < threshold:
                        silent_chunks += 1
                        if silent_chunks > silence_limit:
                            print("Sessizlik algılandı, kayıt bitiyor.")
                            break
                    else:
                        silent_chunks = 0 # Reset silence counter
                        
    except KeyboardInterrupt:
        print("\nKayıt kullanıcı tarafından durduruldu.")
        if not buffers:
            return None

    if buffers:
        full_audio = np.concatenate(buffers, axis=0)
        wav.write(output_filename, sample_rate, full_audio)
        return os.path.abspath(output_filename)
    return None

if __name__ == "__main__":
    # Test VAD
    path = record_audio()
    if path:
        print(f"Kayıt tamamlandı: {path}")
