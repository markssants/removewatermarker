# Removedor de Marca d'Água (local)

Requisitos: Python 3.11 e ffmpeg (`brew install ffmpeg`).

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
# modelo da IA LaMa (~200 MB, uma única vez)
mkdir -p models && curl -L -o models/big-lama.pt https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt
.venv/bin/python app.py
```

Abra http://localhost:5050, envie o vídeo, desenhe um retângulo sobre a marca e clique em **Remover**.

- **Rápido (delogo)**: filtro do ffmpeg, interpola a região a partir das bordas. Muito rápido.
- **Inpainting (OpenCV)**: reconstrói a região frame a frame (em memória, sem salvar imagens no disco).

- **IA LaMa**: recria a textura da área com um modelo local (usa a GPU em Macs Apple Silicon). Melhor qualidade, mais lento.

**Ajustes:** use *Só o logo/texto* para apagar apenas os pixels da marca (funciona quando o fundo se mexe e a marca fica parada) e *Ver prévia neste frame* para calibrar antes de processar.

**Enquadramento:** escolha *Enquadramento* acima do vídeo e arraste a parte que deve ficar, ou digite quantos pixels cortar de cada lado (tem formatos prontos como 9:16 e 1:1). É aplicado na mesma exportação, depois da remoção.

**HDR (iPhone):** vídeos HDR/10 bits são processados em 16 bits e exportados em HEVC 10 bits com as mesmas marcações de cor (BT.2020/HLG), então continuam HDR. Vídeos comuns saem em H.264. Em *Exportar como* dá para escolher **Compatível** (H.264 SDR 8 bits) quando precisar que toque em qualquer lugar.

**Corte:** defina entrada e saída (em segundos) para exportar só um trecho. Os campos vazios significam início e fim do vídeo.

Use apenas em vídeos seus ou que você tem direito de editar.

## Ligar e desligar

Duplo clique em `Ligar-Desligar.command`: liga (e abre o navegador) ou desliga o servidor.
