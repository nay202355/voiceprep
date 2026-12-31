# VoicePrep

Local audio preparation for speech and TTS datasets. VoicePrep extends the
[OpenVPI Audio Slicer](https://github.com/openvpi/audio-slicer) project with a
batch pipeline. It retains the upstream slicing engine, history and MIT license.

**Version 0.1.0 — early preview.** Contributions and bug reports are welcome.

## What is new

- Recursive batch processing of local audio and conversion to mono PCM16 WAV.
- Two segmentation presets powered by the original `slicer2.py` engine.
- Peak normalization with a configurable maximum gain.
- Rejection of very short and quiet segments, before normalization.
- Machine-readable JSON manifest with input/output peak and RMS levels, clip
  lengths, gain applied and failures.
- New output directory required; source files are never overwritten.
- Built-in smoke tests using synthetic audio and the actual upstream slicer.

VoicePrep runs locally and does not upload recordings. It does not generate
speech, identify speakers or verify the quality of a transcript.

## Quick start

Requirements: Python 3.10+, NumPy, and FFmpeg available on PATH.

```bash
git clone https://github.com/nay202355/voiceprep.git
cd voiceprep
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy
python voiceprep.py --help
python voiceprep.py --self-test
python voiceprep.py recordings --output prepared --preset speech
```

On Windows, activate the virtual environment with `.venv\\Scripts\\activate`
instead of the source command. Install FFmpeg separately if needed. On macOS,
Homebrew users can use `brew install ffmpeg`.

```bash
python voiceprep.py narration.wav -o narration_prepared --preset longform --sample-rate 24000
python voiceprep.py clips -o dataset_v1 --target-peak -3 --max-gain 12
```

The default sample rate is 24 kHz. The preset names indicate processing
intent, not validation against specific TTS models. Tune the output rate,
peak target and clip lengths to match your downstream model.

Output:

```text
prepared/
  manifest.json
  clips/
    sample.wav.clips/
      0000.wav
      0001.wav
```

The manifest includes rejected clips and individual file errors. A nonzero
exit status indicates one or more failed files or zero accepted clips.
The script refuses existing output directories and output nested under an input
directory.

## Testing and limitations

Run `python voiceprep.py --self-test`. The tests cover gain limits, peak
reduction, silence, output-path protection and a real FFmpeg + upstream slicing
batch with a malformed-file case.

Tested initially in Linux with Python 3.12, NumPy and FFmpeg using synthetic
audio only. macOS and Windows compatibility and real speech datasets still
require validation. The engine uses amplitude-based silence detection, not a
neural VAD; loud background noise may prevent splits. Peak normalization is
not LUFS normalization. Long files are kept in memory with a default limit
of 30 minutes per source. Use only audio that you have permission to process.

## Português (Brasil)

O VoicePrep é uma ferramenta local de preparação de áudio para conjuntos
de dados destinados à síntese de voz. Reúne segmentação por silêncio,
conversão de formatos, normalização de pico com ganho limitado, filtragem
de segmentos muito curtos ou silenciosos e relatório de processamento.
O código original do Audio Slicer continua disponível neste repositório.

Instale Python, NumPy e FFmpeg seguindo os passos acima. Para processar uma
pasta, use:

```bash
python voiceprep.py gravacoes --output preparado --preset speech
```

Os originais não são alterados. A detecção de silêncio não identifica fala
com inteligência artificial, e as configurações devem ser validadas para
cada modelo de voz.

## Roadmap

- Test real speech corpora and Apple Silicon.
- Add model-specific presets backed by reproducible validation.
- Add configurable VAD and a dry-run plan.
- Improve manifest and dataset export formats.

## Attribution and license

The upstream project is [openvpi/audio-slicer](https://github.com/openvpi/audio-slicer);
its original code, authorship and license are retained. For the original
algorithm, parameter details and API examples, see the
[upstream documentation](https://github.com/openvpi/audio-slicer#readme).
VoicePrep is independently maintained as a fork by `nay202355`.
The new VoicePrep code is released under the same MIT license; see LICENSE
for the original copyright notice and terms.
