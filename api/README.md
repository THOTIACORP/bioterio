# API de análise comportamental · Biotério Forte

Recebe uma **imagem** ou um **vídeo** (térmico ou normal, filmado de cima) e devolve:

- segmentação de cada animal (YOLO-seg);
- nariz, centro do corpo e base da cauda, com identidade mantida ao longo do vídeo;
- comportamentos sociais e individuais (classificadores treinados nos dados da MABe);
- métricas: distância, velocidades, imobilidade, zona central, contato entre animais, intensidade térmica, mapas de ocupação;
- **mapa de deslocamento de cada animal**: trajetória da cabeça (vermelho), do corpo (verde) e da cauda (azul), com o deslocamento total de cada parte em cm e pixels;
- arquivos: vídeo anotado (H.264), CSVs, JSON e um ZIP com tudo.

A página `demo/` do site é o front-end desta API.

## Rodar no seu computador (Windows)

1. Instale o **Python 3.10+** (python.org, marque *Add python.exe to PATH*).
2. Extraia o `rodent_behavior_model.zip` (saída do notebook do Kaggle) dentro de `api/model/`.
   Fica `api/model/rodent_behavior_model/seg_model/best.pt`.
3. Dê dois cliques em **`api/run_api.bat`**.
   Na primeira vez ele cria o ambiente e instala tudo (PyTorch com CUDA se houver GPU NVIDIA). Demora alguns minutos.
4. O navegador abre em **http://localhost:8000/demo/**.

Linux/macOS: `bash api/run_api.sh`.

## Usar pelo site publicado

A página `https://bioterioforte.com.br/demo/` funciona como front-end da API que estiver rodando no seu computador:
abra a página, confira o endereço `http://localhost:8000` no cartão *Conexão com a API* e clique em *Conectar*.
O Chrome pode pedir permissão para o site acessar a rede local; aceite.
Sem API ligada, a página mostra o **resultado de exemplo**.

Para outras pessoas usarem pela internet, a API precisa estar num servidor com GPU (ou exposta com um túnel,
como Cloudflare Tunnel ou ngrok). Nesse caso, coloque o endereço público no campo da API e inclua a origem do site em `ALLOWED_ORIGINS`.

## Docker (servidor com GPU)

```bash
docker build -t bioterio-api -f api/Dockerfile .
docker run --gpus all -p 8000:8000 -v $(pwd)/api/model:/site/api/model bioterio-api
```

## Endpoints

| Método | Rota | O que faz |
|---|---|---|
| GET | `/api/health` | status, GPU, ações que o modelo conhece, fila |
| POST | `/api/analyze` | envia arquivo (multipart) e cria uma análise; retorna `id` |
| GET | `/api/jobs/{id}` | progresso (`stage`, `progress` 0–1) e, quando pronto, `result` |
| GET | `/api/jobs/{id}/files/{nome}` | baixa um arquivo do resultado (`?download=true` para salvar) |
| GET | `/api/jobs` | últimas análises |
| DELETE | `/api/jobs/{id}` | apaga uma análise |

Documentação interativa: **http://localhost:8000/docs**

Campos do `POST /api/analyze`:

| Campo | Padrão | Descrição |
|---|---|---|
| `file` | — | imagem (jpg, png, tif…) ou vídeo (mp4, avi, mov, mkv…) |
| `n_animals` | 2 | animais no vídeo (1–6) |
| `species` | `mouse` | `mouse` ou `rat` (escala automática e limiares) |
| `pix_per_cm` | vazio | escala; vazio = estimada pelo tamanho do animal |
| `thermal_to_gray` | true | converte para cinza antes da segmentação |
| `conf` | 0.35 | confiança mínima da detecção |
| `max_seconds` | vazio | analisa só o começo do vídeo |
| `render` | true | gera o vídeo anotado |
| `immobile_cm_s` | 2 / 3 | limiar de imobilidade |
| `contact_cm` | 2,5 / 5 | distância de contato |

Exemplo com `curl`:

```bash
curl -F "file=@video.mp4" -F n_animals=2 -F species=mouse http://localhost:8000/api/analyze
curl http://localhost:8000/api/jobs/<id>
```

## Arquivos gerados (vídeo)

| Arquivo | Conteúdo |
|---|---|
| `video_anotado.mp4` | máscaras, IDs, pontos do corpo e ações em cada quadro |
| `tracking.csv` | pontos do corpo por quadro, no formato da MABe (`video_frame, mouse_id, bodypart, x, y`) |
| `comportamentos.csv` | cada episódio: agente, alvo, ação, início e fim |
| `resumo_comportamentos.csv` | episódios, tempo total, % do vídeo, duração média, latência |
| `metricas_animais.csv` | distância, velocidades, imobilidade, zona central, comprimento, térmico, deslocamento de cabeça/corpo/cauda (cm e px) |
| `metricas_pares.csv` | distância entre animais, contato, nariz-nariz, primeiro contato |
| `deslocamento_animalN.png` | mapa de deslocamento do animal N (cabeça, corpo, cauda) em fundo branco |
| `deslocamento_animalN_quadro.png` | o mesmo mapa sobre um quadro do vídeo |
| `serie_temporal.csv` | velocidade, distância entre animais e intensidade ao longo do tempo |
| `resultado.json` | tudo acima + mapas de ocupação |
| `analise_completa.zip` | todos os arquivos |

## Configuração

Variáveis de ambiente: `MODEL_DIR`, `JOBS_DIR`, `MAX_UPLOAD_MB` (1024), `JOB_TTL_HOURS` (48), `ALLOWED_ORIGINS`, `PORT` (8000), `HOST`.

Análises ficam em `api/jobs/` e são apagadas depois de `JOB_TTL_HOURS`. O arquivo enviado é apagado assim que a análise termina.
Uma análise roda por vez; as outras aguardam na fila.

## Limites

- Partes do corpo vêm da forma da máscara (não de um modelo de pose).
- Sem `pix_per_cm`, as medidas em cm são estimadas.
- Intensidade térmica é relativa (0–255), não temperatura calibrada.
- Saltos acima de 150 cm/s (camundongo) ou 250 cm/s (rato) são tratados como erro de rastreamento: não entram no deslocamento nem são ligados no mapa.
- Confira trechos do vídeo anotado antes de usar os números em estudos.
