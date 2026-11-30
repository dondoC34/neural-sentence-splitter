# Neural Sentence Splitter — Piano Completo di Architettura e Implementazione

> **Stato**: **FINALIZZATO — Pronto per l'Implementazione** (Sessione `/grill-me` completata)

---

## 1. Obiettivo e Panoramica del Sistema
Realizzare un framework Python basato su modelli Transformer **cased** per dividere un testo arbitrariamente lungo in inglese in frasi (e sotto-frasi autonome separate da `:` o `;`), formulando il problema come **Token Classification binaria** con mapping deterministico tra caratteri e token (`offset_mapping`) e inference iterativa **"una frase alla volta"**.

---

## 2. Decisioni Architetturali Consolidate

### D1. Lingua Target, Modello Base e Tokenizer (Punto 1 & 6)
- **Lingua Target**: Inglese (`en`).
- **Modello di Default**: `bert-base-cased` (WordPiece cased, contesto massimo `512` token).
- **Configurabilità**: Il parametro `model_name_or_path` è parametrizzato in tutta la pipeline per consentire l'uso trasparente di qualsiasi checkpoint HuggingFace cased compatibile con `AutoModelForTokenClassification` e `AutoTokenizer(..., use_fast=True)` (es. `answerdotai/ModernBERT-base`, `roberta-base`).
- **Vincolo di Coerenza Tokenizer-Modello (Punto 6)**: Il dataset pre-processato è strettamente accoppiato al tokenizer del modello scelto; i metadati del dataset salvano il `tokenizer_name_or_path` per verificare a runtime che training e inference usino esattamente lo stesso vocabolario e la stessa segmentazione subword.

### D2. Convenzione delle Label e Allineamento Testo $\leftrightarrow$ Token (Punti 2 & 6)
- **Definizione delle Label per Token**:
  - `1`: **Ultimo token** di una frase o sotto-frase (es. il punto finale `.`, `?`, `!`, i due punti `:`, il punto e virgola `;`, le virgolette/parentesi di chiusura finali `."` / `.)`, o l'ultimo sub-token dell'ultima parola qualora mancasse punteggiatura).
  - `0`: Tutti gli altri token di contenuto della frase.
  - `-100`: Token speciali (`[CLS]`, `[SEP]`, `[PAD]`), ignorati dal calcolo della loss.
- **Mapping Deterministico tramite `return_offsets_mapping=True`**:
  - Ogni frase $S_i$ viene ripulita con `.strip()` prima della concatenazione con `" "`.
  - L'invariante matematico garantisce che l'ultimo carattere di ogni frase $S_i$ nel blocco concatenato (`end_char`) sia un carattere non-whitespace seguito da uno spazio `" "` (o dalla fine della stringa).
  - Poiché il Fast Tokenizer non crea mai un token che attraversa uno spazio bianco, esiste **sempre** un unico token $t$ il cui `offset_mapping[t][1] == end_char`. Solo quel token $t$ riceve label `1`.
  - In questo modo `len(labels) == len(input_ids)` è sempre garantito al 100% anche in presenza di subword multiple o punteggiatura composta (`...`, `?!`, `."`).

### D3. Architettura del Modello e Loss Pesata (Punti 3 & 4)
- **Classe HuggingFace**: `AutoModelForTokenClassification.from_pretrained(model_name, num_labels=2)`.
- **Formulazione**:
  - A livello dell'intera sequenza di input sono presenti molteplici label `1` (una alla fine di ciascuna frase nel blocco).
  - A livello del singolo token $t$, la classificazione è binaria mutuamente esclusiva (`0` vs `1`) con 2 logit in uscita `[logit_0, logit_1]`.
- **Gestione dello Sbilanciamento Classi (`0` ~95% vs `1` ~5%)**:
  - Sottoclasse custom `WeightedTokenClassificationTrainer(Trainer)` che sovrascrive `compute_loss`.
  - Utilizzo di `torch.nn.CrossEntropyLoss(weight=class_weights, ignore_index=-100)`.
  - I `class_weights = [w_0, w_1]` vengono calcolati dinamicamente sulle frequenze dei token validi (`labels != -100`) del training set, con fattore di smoothing/capping configurabile (es. radice quadrata del rapporto $\sqrt{N_0 / N_1}$ o `max_pos_weight`) per bilanciare Precision e Recall senza generare falsi positivi.

### D4. Costruzione del Dataset e Continuità del Contesto (Punti 4 & 6)
- **Sorgente Dati**: **Universal Dependencies (`universal_dependencies`, subset `en_ewt`)** tramite HuggingFace `datasets`.
- **Preservazione della Continuità Contestuale**:
  - Le frasi in `en_ewt` sono raggruppate e ordinate sequenzialmente per documento originale (identificato tramite il prefisso documentale di `sent_id` / metadati `newdoc id`).
  - I blocchi di training vengono costruiti concatenando esclusivamente **$K \in [2, 10]$ frasi consecutive appartenenti allo stesso documento**, così da preservare la coerenza semantica, i riferimenti anaforici e i connettivi discorsivi tra frasi adiacenti.
  - Il packing aggiunge frasi consecutive finché il totale dei token (inclusi `[CLS]` e `[SEP]`) è $\le \text{max\_length}$ (`512`), **senza mai troncare una frase a metà**.

### D5. Gestione della Punteggiatura e Copertura di `:` e `;`
- **Nessuna rimozione della punteggiatura**: La punteggiatura originale viene sempre mantenuta.
- **Copertura esplicita dei boundary su `:` e `;`** (es. *"Today I played volleyball at the park: once we arrived and set up the court, we had a lot of fun"* $\rightarrow$ 2 sotto-frasi divise su `:`):
  1. **Pre-split naturale sul corpus `en_ewt`**: Prima del packing, ogni frase di `en_ewt` contenente `: ` o `; ` (seguiti da spazio, escludendo quindi orari `10:30`, URL `http://`, rapporti `2:1`) viene divisa in sotto-frasi se sia la porzione a sinistra sia quella a destra contengono almeno `min_clause_words = 3` parole. Il simbolo `:` o `;` resta alla fine della prima sotto-frase e riceve label `1`.
  2. **Augmentation contestuale tra frasi consecutive (`p = 0.15`)**: Durante il packing di frasi consecutive dello stesso documento, nel 15% delle giunzioni in cui la frase $S_i$ termina con `.`, il punto `.` viene sostituito con `:` o `;` e la prima parola di $S_{i+1}$ viene resa minuscola (salvo che sia il pronome `"I"` o abbia POS tag `PROPN` in `en_ewt`).

### D6. Strategia di Inference Iterativa "Una Frase per Volta" (Punto 5)
Dato un testo di input `text` di lunghezza arbitraria:
1. **Inizializzazione**: `remaining_text = text.strip()`, `sentences = []`.
2. **Ciclo iterativo** (finché `remaining_text` non è vuoto):
   - **Pre-slicing del buffer di caratteri**: Si estrae `chunk = remaining_text[:char_buffer_size]` (default `char_buffer_size = 2500` caratteri, più che sufficienti a coprire 512 token senza dover ri-tokenizzare l'intero documento residuo ad ogni step).
   - **Tokenizzazione**: `encoded = tokenizer(chunk, max_length=512, truncation=True, return_offsets_mapping=True, return_tensors="pt")`.
   - **Forward pass**: Si ottengono i logit per i token di contenuto (escludendo `[CLS]` in posizione `0` e `[SEP]` finale) e si calcola $p_t = P(y_t = 1) = \text{softmax}(\text{logits}_t)[1]$.
   - **Ricerca del PRIMO `1`**: Si cerca il primo indice di token di contenuto $t^*$ tale che $p_{t^*} \ge \tau$ (default $\tau = 0.5$).
   - **Caso 1 — Boundary trovato ($t^*$ esiste)**:
     - Si legge `split_char = offset_mapping[t^*][1]`.
     - Si aggiunge `remaining_text[:split_char].strip()` a `sentences`.
     - Si aggiorna `remaining_text = remaining_text[split_char:].lstrip()`.
   - **Caso 2 — Nessun `1` trovato e il testo residuo NON è stato troncato** (tutto `remaining_text` è entrato nella finestra da 512 token):
     - Tutto `remaining_text` costituisce l'ultima frase: la si aggiunge a `sentences` e il ciclo **termina**.
   - **Caso 3 — Nessun `1` trovato ma la finestra da 512 token è PIENA/TRONCATA** (frase anomala $>512$ token, prevenzione loop infinito):
     - *Soft fallback*: Si seleziona $t^* = \arg\max_t p_t$ se $\max_t p_t \ge \tau_{\min}$ (default $\tau_{\min} = 0.15$).
     - *Hard fallback*: Se nessun token raggiunge $\tau_{\min}$, si forza $t^*$ all'ultimo token di contenuto della finestra (` len(content_tokens) - 1`, immediatamente prima di `[SEP]`).
     - Si taglia a `split_char = offset_mapping[t^*][1]` e si avanza `remaining_text`, garantendo **terminazione matematica in tempo finito**.

### D7. Metriche di Valutazione
1. **Token-Level Boundary Metrics**:
   - `precision_boundary`, `recall_boundary`, `f1_boundary` calcolate esclusivamente sulla classe positiva `1` (ignorando `-100`).
   - Il salvataggio del miglior checkpoint durante il training avviene massimizzando `f1_boundary` sul validation set (`metric_for_best_model="f1_boundary"`).
2. **End-to-End Sentence Splitting Metrics**:
   - `exact_sentence_f1`, `exact_sentence_precision`, `exact_sentence_recall`: esegue `NeuralSentenceSplitter.split()` sui blocchi di test ricostruiti e confronta la lista di frasi predette con la lista di frasi ground-truth.

### D8. Salvataggio e Caricamento tramite Singolo File Binario + Git LFS
- **Motivazione**: Conoscendo il nome del backbone (es. `bert-base-cased`), non è necessario salvare l'intera directory HuggingFace (`config.json`, `vocab.txt`, `tokenizer.json`, `special_tokens_map.json`, ecc.). Basta esportare **un unico file binario** contenente i pesi fine-tunati (`state_dict`) e i metadati minimi (`backbone`, `num_labels=2`, `threshold`).
- **Supporto Dual-Format (`.pt`/`.bin` e `.safetensors`) basato sull'estensione del singolo file**:
  - **`.pt` / `.bin`**: Salva e carica con `torch.save({"backbone": backbone, "num_labels": 2, "threshold": threshold, "state_dict": model.state_dict()}, path)` e `torch.load(path, map_location=device, weights_only=True)`.
  - **`.safetensors`**: Salva e carica con `safetensors.torch.save_file(state_dict, path, metadata={"backbone": backbone, "num_labels": "2", "threshold": str(threshold)})` e `safetensors.torch.safe_open(path, framework="pt")` (zero-copy e sicuro).
- **Meccanismo di Caricamento (`NeuralSentenceSplitter.from_binary(binary_path, backbone=None)`)**:
  1. Legge dal singolo file binario i metadati (recuperando `backbone`, `num_labels`, `threshold`, con possibilità di override esplicito del parametro `backbone`).
  2. Istanzia lo scheletro dell'architettura tramite `AutoConfig.from_pretrained(backbone, num_labels=2)` e `AutoModelForTokenClassification.from_config(config)` — **senza dover scaricare i 400MB di pesi base originali da HuggingFace Hub durante l'inference**.
  3. Carica lo `state_dict` direttamente dal singolo file binario (`model.load_state_dict(state_dict)`).
  4. Istanzia il Fast Tokenizer con `AutoTokenizer.from_pretrained(backbone, use_fast=True)`.
- **Integrazione Git LFS (`.gitattributes` & `.gitignore`)**:
  - Configurazione di `.gitattributes` per tracciare con Git LFS i file `*.pt`, `*.bin`, `*.safetensors`.
  - I checkpoint intermedi di training (es. in `runs/` o `checkpoints/`) restano ignorati da Git, mentre il singolo binario finale esportato (es. in `models/sentence_splitter.safetensors` o `models/sentence_splitter.pt`) è tracciabile e versionabile tramite Git LFS.

---

## 3. Struttura del Repository e Moduli (`uv` + `src/` layout)

```text
neural-sentence-splitter/
├── .gitattributes                         # Regole Git LFS per *.pt, *.bin, *.safetensors
├── pyproject.toml                         # Configurazione uv, dipendenze (torch, transformers, safetensors, datasets, scikit-learn, pytest) e script CLI
├── main.py                                # Script di entrypoint rapido: carica il binary più recente da models/ e splitta un testo di esempio
├── README.md                              # Documentazione d'uso
├── PLAN.md                                # Questo documento di piano architetturale
├── models/                                # Cartella destinata ai singoli file binari finali (Git LFS) e alla MODEL_CARD.md generata a fine training
├── src/
│   └── neural_sentence_splitter/
│       ├── __init__.py                    # Esporta NeuralSentenceSplitter e configurazioni
│       ├── config.py                      # Dataclass per DataConfig, TrainingConfig, InferenceConfig
│       ├── data/
│       │   ├── __init__.py
│       │   ├── preprocessing.py           # Caricamento UD en_ewt, raggruppamento per doc, pre-split ':'/';', augmentation
│       │   └── dataset.py                 # Packing di K frasi consecutive, offset_mapping -> labels (0, 1, -100), PyTorch Dataset
│       ├── modeling/
│       │   ├── __init__.py
│       │   ├── trainer.py                 # WeightedTokenClassificationTrainer + calcolo class_weights dinamici
│       │   ├── serialization.py           # save_binary / load_binary / find_latest_binary per singolo file (.pt/.bin e .safetensors)
│       │   ├── model_card.py              # Generazione automatica della Model Card (MODEL_CARD.md) a fine training
│       │   └── metrics.py                 # compute_metrics (Precision/Recall/F1 sulla classe 1) + Exact Sentence F1
│       ├── inference/
│       │   ├── __init__.py
│       │   └── splitter.py                # Classe NeuralSentenceSplitter (from_binary, from_latest_binary, save_binary, split)
│       └── cli.py                         # Entrypoint CLI (prepare-data, train, export-binary, evaluate, split)
└── tests/
    ├── test_preprocessing.py              # Test pre-split su ':' e ';', esclusioni orari/URL e raggruppamento documento
    ├── test_offset_alignment.py           # Test invariante len(labels) == len(input_ids) e offset_mapping su punteggiatura complessa
    ├── test_trainer_loss.py               # Test weighted CrossEntropyLoss, ignore_index=-100 e metriche
    ├── test_serialization.py              # Test round-trip save_binary / from_binary (.pt e .safetensors), find_latest_binary e Model Card
    └── test_inference_splitter.py         # Test loop iterativo "primo 1", testo lungo e fallback anti-loop infinito
```

---

## 4. Roadmap di Implementazione (Step-by-Step)
1. **Step 1 — Setup Ambiente (`pyproject.toml` & `uv`)**: Configurazione del pacchetto Python, dipendenze e struttura `src/neural_sentence_splitter`.
2. **Step 2 — Data Pipeline (`preprocessing.py` & `dataset.py`)**:
   - Parsing di `universal_dependencies` (`en_ewt`) preservando i confini dei documenti contigui.
   - Pre-splitting delle proposizioni su `: ` e `; ` ($\ge 3$ parole per lato) + augmentation contestuale (15%).
   - Costruzione dei blocchi di $K \in [2, 10]$ frasi consecutive e generazione delle label `[0, 1, -100]` tramite `offset_mapping`.
3. **Step 3 — Modeling, Training & Single-Binary Serialization (`trainer.py`, `serialization.py`, `metrics.py`)**:
   - Implementazione di `WeightedTokenClassificationTrainer` con `CrossEntropyLoss` pesata e metriche focalizzate sulla classe `1`.
   - Implementazione di `save_binary()` e `load_binary()` per esportare/ricaricare il modello fine-tunato da **un unico file binario** (`.pt`/`.bin` o `.safetensors`) istanziando l'architettura da `AutoConfig.from_pretrained(backbone)` + configurazione `.gitattributes` per Git LFS.
4. **Step 4 — Motore di Inference (`splitter.py`)**:
   - Implementazione di `NeuralSentenceSplitter.split(text)` con buffer slicing, taglio al primo `1` tramite `offset_mapping`, e fallback a due livelli (soft/hard).
5. **Step 5 — CLI & Suite di Test (`cli.py` & `tests/`)**:
   - Comandi CLI per preparazione dati, training, valutazione e inference da terminale.
   - Verifica completa tramite `pytest`.
