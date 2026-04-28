# Document Intelligence

A comprehensive pipeline for extracting structured information from unstructured documents. Covers layout detection (region segmentation), table extraction (structure and cell recovery), form parsing (key-value pair extraction), document classification, and OCR post-processing. Turns scanned PDFs, photographs of forms, and digital documents into machine-readable structured data.

## Theory & Background

### Why Documents Are Hard

A human glances at an insurance claim form and instantly sees the title, the table of line items, the signature block, and the handwritten notes in the margin. A machine sees a flat grid of pixels with no inherent structure. The gap between pixels and meaning is enormous — documents mix text, tables, figures, handwriting, stamps, and logos in layouts that vary wildly across organizations, industries, and even individual pages within the same document.

Traditional OCR handles the character recognition step, but that's only the beginning. Knowing that a page contains the string "Total: $4,250.00" is useless without knowing that it's the grand total in a table footer, not a line item or a header. Document intelligence is about recovering the *structure* — which regions are tables, which are paragraphs, where the form fields are, and how they relate to each other.

### Layout Detection

Layout detection segments a document image into semantic regions: text blocks, tables, figures, headers, footers, and page numbers. Modern approaches treat this as an object detection problem, applying architectures like Faster R-CNN or DETR to document images.

The input is a document page image $I \in \mathbb{R}^{H \times W \times 3}$. A detection model predicts a set of bounding boxes with class labels:

```math
\{(b_i, c_i, s_i)\}_{i=1}^{N} = f_{\text{detect}}(I)
```

where $b_i = (x_1, y_1, x_2, y_2)$ is the bounding box, $c_i \in \{\text{text}, \text{table}, \text{figure}, \text{header}, \ldots\}$ is the region class, and $s_i \in [0, 1]$ is the confidence score.

The loss function combines classification and localization:

```math
\mathcal{L}_{\text{layout}} = \mathcal{L}_{\text{cls}}(c_i, \hat{c}_i) + \lambda \cdot \mathcal{L}_{\text{box}}(b_i, \hat{b}_i)
```

where $\mathcal{L}_{\text{cls}}$ is the focal loss for class prediction and $\mathcal{L}_{\text{box}}$ is the GIoU loss for box regression. The focal loss addresses the severe class imbalance in documents — most regions are text, while tables and figures are rare:

```math
\text{FL}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)
```

where $\gamma$ controls how much the loss down-weights easy examples (typically $\gamma = 2$), and $\alpha_t$ balances positive and negative classes.

### Document Processing Pipeline

```mermaid
flowchart TD
    Input["Document Input (PDF / Image / Scan)"]
    OCR["OCR Engine (Tesseract / Cloud API)"]
    Layout["Layout Detection"]
    Classify["Document Classification"]

    Input --> OCR
    Input --> Layout
    Input --> Classify

    Layout --> TextRegions["Text Regions"]
    Layout --> TableRegions["Table Regions"]
    Layout --> FormRegions["Form Regions"]
    Layout --> FigureRegions["Figure Regions"]

    TextRegions --> PostOCR["OCR Post-Processing"]
    TableRegions --> TableExtract["Table Structure Recognition"]
    FormRegions --> FormParse["Form Key-Value Extraction"]

    PostOCR --> Structured["Structured Output (JSON)"]
    TableExtract --> Structured
    FormParse --> Structured
    Classify --> Structured

    style Layout fill:#e74c3c,color:#fff
    style TableExtract fill:#3498db,color:#fff
    style FormParse fill:#2ecc71,color:#fff
    style Classify fill:#9b59b6,color:#fff
```

### Table Extraction

Table extraction is a two-stage problem: first detect the table boundaries, then recover the internal structure (rows, columns, cells, spanning cells). The structure recognition step is what makes this genuinely difficult — tables in the wild have merged cells, missing borders, nested headers, and inconsistent formatting.

**Stage 1 — Table detection** uses the layout detector to find table regions. **Stage 2 — Structure recognition** predicts the row and column separators within the detected region.

Given a table region image $T \in \mathbb{R}^{h \times w \times 3}$, the structure model predicts row separators $\{r_j\}$ and column separators $\{c_k\}$. The intersection of rows and columns defines cells. For each cell $(j, k)$, the model predicts the content span:

```math
\text{cell}_{j,k} = \text{OCR}(T[r_j:r_{j+1}, c_k:c_{k+1}])
```

Spanning cells (merged across rows or columns) are handled by predicting adjacency relations between cells. The adjacency matrix $A \in \{0, 1\}^{M \times M}$ indicates which cells should be merged, where $M$ is the number of detected primitive cells.

The table edit distance (TEDS) metric evaluates extraction quality by computing the tree edit distance between the predicted and ground-truth HTML table structures, normalized to $[0, 1]$:

```math
\text{TEDS}(T_{\text{pred}}, T_{\text{gt}}) = 1 - \frac{\text{EditDist}(\text{tree}(T_{\text{pred}}), \text{tree}(T_{\text{gt}}))}{\max(|\text{tree}(T_{\text{pred}})|, |\text{tree}(T_{\text{gt}})|)}
```

### Form Parsing

Forms are structured documents with labeled fields — name, date, address, checkboxes, signatures. Form parsing extracts key-value pairs by detecting field labels and their associated values, then linking them.

The approach uses a combination of spatial and semantic features. For each text segment $t_i$ detected by OCR, the model predicts whether it is a **key** (field label), a **value** (field content), or **other** (header, instruction text):

```math
p(y_i \mid t_i, \mathbf{c}_i) = \text{softmax}(\mathbf{W} \cdot [\text{emb}(t_i); \mathbf{c}_i] + \mathbf{b})
```

where $\text{emb}(t_i)$ is the text embedding and $\mathbf{c}_i = (x_i, y_i, w_i, h_i)$ encodes the spatial position. After classifying segments, a linking model pairs each key with its value based on spatial proximity and reading order:

```math
\text{score}(k_i, v_j) = \mathbf{q}_{k_i}^\top \mathbf{k}_{v_j} + \alpha \cdot \text{spatial\_dist}(k_i, v_j)
```

### Form Parsing Sequence

```mermaid
sequenceDiagram
    participant D as Document Image
    participant O as OCR Engine
    participant S as Segment Classifier
    participant L as Key-Value Linker
    participant V as Validator

    D->>O: Extract text + bounding boxes
    O->>S: Text segments with positions
    S->>S: Classify each segment (key / value / other)
    S->>L: Keys and values with positions
    L->>L: Compute pairwise linking scores
    L->>L: Hungarian matching (key → value)
    L->>V: Candidate key-value pairs
    V->>V: Schema validation + confidence filtering
    V-->>D: Structured form data (JSON)
```

### Document Classification

Document classification assigns a category to each page or document — invoice, receipt, contract, medical record, tax form. This enables routing documents to the correct extraction pipeline.

A document classifier combines visual features (page layout, logos, formatting) with textual features (keywords, patterns). The multi-modal fusion approach concatenates image and text representations:

```math
\mathbf{h}_{\text{doc}} = \text{MLP}([\text{ViT}(I); \text{BERT}(\text{OCR}(I))])
```

```math
p(c \mid I) = \text{softmax}(\mathbf{W}_c \cdot \mathbf{h}_{\text{doc}} + \mathbf{b}_c)
```

where $\text{ViT}(I)$ extracts visual features and $\text{BERT}(\text{OCR}(I))$ extracts textual features from the OCR output. The concatenated representation captures both the visual appearance and the semantic content of the document.

### Document Classification State Machine

```mermaid
stateDiagram-v2
    [*] --> Received: Document uploaded
    Received --> Preprocessing: Normalize + deskew
    Preprocessing --> OCRComplete: Text extracted
    OCRComplete --> Classifying: Run classifier

    Classifying --> HighConfidence: score > 0.9
    Classifying --> LowConfidence: score ≤ 0.9

    HighConfidence --> Routed: Send to extraction pipeline
    LowConfidence --> ManualReview: Flag for human review
    ManualReview --> Routed: Human confirms class

    Routed --> Extracting: Run domain-specific extractor
    Extracting --> Validated: Schema check passed
    Extracting --> Failed: Extraction error
    Failed --> ManualReview: Re-queue for review
    Validated --> [*]: Structured output ready
```

### Processing Timeline

```mermaid
gantt
    title Document Processing Pipeline
    dateFormat X
    axisFormat %s

    section Ingestion
        PDF to images          :0, 1
        Image preprocessing    :1, 2
        Deskew + denoise       :2, 3

    section Analysis
        OCR extraction         :3, 6
        Layout detection       :3, 5
        Document classification:3, 4

    section Extraction
        Table extraction       :6, 9
        Form parsing           :6, 8
        Text block assembly    :5, 7

    section Post-Processing
        OCR error correction   :9, 10
        Schema validation      :10, 11
        JSON output            :11, 12
```

### Tradeoffs and Alternatives

| Aspect | This Implementation | Alternative | Tradeoff |
|--------|-------------------|-------------|----------|
| **Layout detection** | Faster R-CNN with ResNet backbone | LayoutLMv3 (multi-modal transformer) | CNN detectors are faster and simpler to train; LayoutLM captures text-layout interactions but requires pre-training on large document corpora |
| **Table structure** | Row/column separator prediction | Graph neural network on cell adjacency | Separator prediction is intuitive and works well for regular tables; GNN handles irregular and borderless tables better but is harder to train |
| **Form parsing** | Spatial + semantic segment classification | LayoutLMv2 token classification | Segment-level classification is lightweight and interpretable; token-level models capture finer-grained relationships but need more training data |
| **OCR engine** | Tesseract (open source) | Cloud APIs (Google Vision, AWS Textract) | Tesseract is free and runs locally; cloud APIs have higher accuracy on degraded documents but add latency and cost |
| **Document classification** | ViT + BERT fusion | Single-stream multi-modal (Donut) | Two-stream fusion is modular and each component can be fine-tuned independently; Donut is end-to-end but requires more GPU memory |

### Key References

- Zhong et al., "PubLayNet: Largest Dataset Ever for Document Layout Analysis" (2019) — [arXiv](https://arxiv.org/abs/1908.07836)
- Xu et al., "LayoutLMv3: Pre-training for Document AI with Unified Text and Image Masking" (2022) — [arXiv](https://arxiv.org/abs/2204.08387)
- Smock et al., "PubTables-1M: Towards Comprehensive Table Extraction from Unstructured Documents" (2022) — [arXiv](https://arxiv.org/abs/2110.00061)
- Kim et al., "Donut: Document Understanding Transformer without OCR" (2022) — [arXiv](https://arxiv.org/abs/2111.15664)
- Li et al., "StructuralLM: Structural Pre-training for Form Understanding" (2021) — [ACL Anthology](https://aclanthology.org/2021.acl-long.493/)

## Real-World Applications

Document intelligence automates the extraction of structured data from paper-based and digital documents that organizations process in massive volumes every day. Instead of humans manually reading and typing information from forms, invoices, and contracts, these systems read documents automatically — cutting processing time from minutes per page to seconds.

| Industry | Use Case | Impact |
|----------|----------|--------|
| **Insurance** | Automated claims processing — extracting claimant info, damage descriptions, and amounts from claim forms, medical bills, and police reports | Reduces claims processing time from days to hours, cutting operational costs by 50-70% per claim |
| **Legal** | Contract analysis — extracting parties, dates, clauses, obligations, and renewal terms from legal agreements | Enables law firms to review thousands of contracts during due diligence in days instead of weeks |
| **Healthcare** | Medical records processing — extracting diagnoses, medications, lab results, and procedure codes from clinical documents | Accelerates patient onboarding and insurance pre-authorization, reducing administrative burden on clinical staff |
| **Banking** | KYC (Know Your Customer) — extracting identity information from passports, utility bills, and bank statements for compliance verification | Automates identity verification that previously required manual review, processing applications in minutes instead of days |
| **Government** | Tax form processing and benefits applications — extracting structured data from citizen-submitted forms across hundreds of form types | Enables agencies to process millions of submissions per year with consistent accuracy, reducing backlogs and error rates |

## Project Structure

```
document-intelligence/
├── src/
│   ├── __init__.py
│   ├── layout/
│   │   ├── __init__.py
│   │   ├── detector.py            # Region detection with Faster R-CNN / DETR
│   │   ├── segmenter.py           # Pixel-level layout segmentation
│   │   └── reading_order.py       # Reading order prediction for detected regions
│   ├── tables/
│   │   ├── __init__.py
│   │   ├── detector.py            # Table boundary detection
│   │   ├── structure.py           # Row/column/cell structure recognition
│   │   └── serializer.py          # Table to HTML/CSV/JSON conversion
│   ├── forms/
│   │   ├── __init__.py
│   │   ├── field_detector.py      # Form field and checkbox detection
│   │   ├── kv_extractor.py        # Key-value pair extraction and linking
│   │   └── schema_validator.py    # Output validation against form schemas
│   └── classification/
│       ├── __init__.py
│       ├── classifier.py          # Multi-modal document type classifier
│       ├── features.py            # Visual and textual feature extraction
│       └── ocr_postprocess.py     # OCR error correction and normalization
├── notebooks/
│   └── walkthrough.ipynb          # End-to-end pipeline demonstration
├── requirements.txt
├── .gitignore
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# Detect layout regions in a document image
python -m src.layout.detector --image data/sample_page.png --output results/layout.json

# Extract tables from a PDF page
python -m src.tables.detector --image data/invoice.png --output results/tables.json

# Parse form key-value pairs
python -m src.forms.kv_extractor --image data/claim_form.png --output results/form.json

# Classify document type
python -m src.classification.classifier --image data/document.png --classes invoice,receipt,contract,letter
```

## Implementation Details

### What makes this non-trivial

- **Layout detection on degraded scans**: Real-world documents are skewed, noisy, and have variable resolution. The detector must handle deskewing, adaptive binarization, and resolution normalization before detection. The implementation uses a preprocessing pipeline that estimates skew angle via Hough transform and applies affine correction before feeding to the detector.
- **Borderless table recognition**: Many tables lack visible grid lines, relying only on whitespace alignment. The structure recognizer uses a combination of text alignment analysis and learned separator prediction to infer row/column boundaries even when no lines are drawn, falling back to clustering-based methods when the learned model is uncertain.
- **Key-value linking across complex layouts**: Form fields are not always left-to-right or top-to-bottom. Multi-column forms, nested sections, and checkbox groups require the linker to reason about spatial relationships beyond simple proximity. The implementation uses a bipartite matching algorithm (Hungarian method) with a learned scoring function that combines spatial distance, reading order, and semantic compatibility.
- **Multi-modal classification robustness**: Documents from different scanners, printers, and cameras have vastly different visual characteristics. The classifier must generalize across these variations. The implementation uses aggressive data augmentation (random crops, color jitter, Gaussian noise) during training and ensembles visual and textual predictions with learned confidence weighting.
