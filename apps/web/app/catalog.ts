export type Mode = "image" | "code" | "document";
export type Tool = {
  mode: Mode;
  slug: string;
  name: string;
  description: string;
  intro: string;
  steps: string[];
  faq: [string, string][];
};
export const tools: Tool[] = [
  {
    mode: "image",
    slug: "ai-image-detector",
    name: "AI image detector",
    description:
      "Check a photo for AI generation signals, Content Credentials and editing clues. Review the evidence behind each result.",
    intro:
      "An AI image detector looks for patterns that resemble generated photos. Tracengine separates the experimental model score from embedded provenance and signs of editing.",
    steps: [
      "Choose a JPG, PNG or WebP photo, ideally the original export.",
      "Select Include experimental AI analysis. The standard detector is v2.",
      "Compare the review score with the threshold and inspect any Content Credentials.",
    ],
    faq: [
      [
        "Is the score the percentage of the image made by AI?",
        "No. A review score describes the model’s response to the photo as a whole. It cannot measure the fraction generated or identify who made it.",
      ],
      [
        "What happens with screenshots?",
        "Resizing and recompression can remove useful signals. In a v6.1 research check, the detector flagged only 29 of 200 generated screenshots. Ask for the original when possible.",
      ],
      [
        "What does an inconclusive result mean?",
        "The score did not meet the review threshold. This does not establish that a photo is genuine. Some previews can also abstain.",
      ],
    ],
  },
  {
    mode: "code",
    slug: "ai-code-detector",
    name: "AI code detector",
    description:
      "Review source files, project ZIPs or public GitHub repositories for AI disclosures, Python style signals and line attribution.",
    intro:
      "Tracengine reads source code without executing it. It distinguishes author disclosures, recorded line ranges and experimental Python style signals so you can evaluate them separately.",
    steps: [
      "Upload a source file or ZIP, or import a public GitHub repository.",
      "Add an Agent Trace JSON file for recorded line ranges. Python style analysis is optional.",
      "Compare reported contributions with the project inventory and check for unmatched files.",
    ],
    faq: [
      [
        "Can it detect AI in games and apps?",
        "You can inspect supported source files, including scripts from games and apps. Compiled executables, APKs and installed games cannot reliably reveal authorship.",
      ],
      [
        "How is the AI-tagged line share calculated?",
        "The report counts lines marked as AI in the supplied trace relative to the analyzed lines. Missing records are unknown and the uploaded trace may be incomplete.",
      ],
      [
        "Does it work with JavaScript?",
        "Source inventory, disclosure checks and comparisons support JavaScript. The experimental style classifier covers eligible Python files only.",
      ],
    ],
  },
  {
    mode: "document",
    slug: "document-checker",
    name: "Document checker",
    description:
      "Inspect PDF, DOCX, TXT and Markdown files for revision clues, readable text, tracked changes and differences between drafts.",
    intro:
      "A document check can reveal recorded edits and changes between copies. A single draft cannot establish a complete writing history.",
    steps: [
      "Choose the newer copy of a PDF, Word document or text file.",
      "Add a previous draft if you want a comparison.",
      "Inspect revision evidence and text coverage before interpreting changes.",
    ],
    faq: [
      [
        "Can it tell if an article was written by AI?",
        "Writing style cannot establish authorship. Tracengine checks available document evidence and differences between drafts. It does not assign an AI writing percentage.",
      ],
      [
        "Can I check a scanned PDF?",
        "Yes. English OCR can recover text from scanned pages. Confirm names, dates and figures against the original.",
      ],
      [
        "Will a DOCX reveal every edit?",
        "Only revision data retained in the supplied file is available. Accepting tracked changes or exporting a clean copy can remove that evidence.",
      ],
    ],
  },
  {
    mode: "image",
    slug: "image-manipulation-detector",
    name: "Image manipulation detector",
    description:
      "Look for copied regions, embedded editing history and repeated textures in a single image. Inspect highlighted areas.",
    intro:
      "The single-image check searches for visually similar regions that may indicate a copy-and-paste edit. A pair of red boxes points to areas worth reviewing.",
    steps: [
      "Choose one photo without a comparison file.",
      "Review the editing software and action records, if present.",
      "Switch between the submitted image and any highlighted repeated regions.",
    ],
    faq: [
      [
        "Can I prove a photo was Photoshopped?",
        "A software tag can reflect a routine export. Similar patches occur naturally in windows, leaves and fabric. Neither clue proves manipulation.",
      ],
      [
        "Does this find every kind of editing?",
        "No. A copy-move check may miss retouching, object removal or generative fill. Comparing a trusted earlier image gives a different kind of evidence.",
      ],
    ],
  },
  {
    mode: "image",
    slug: "image-comparison",
    name: "Image comparison",
    description:
      "Compare two versions of a picture with an aligned difference overlay. See the changed area, overlap and tolerance used.",
    intro:
      "The comparison aligns two images and highlights pixels that differ beyond the selected tolerance. It measures visible differences inside the shared area.",
    steps: [
      "Upload the newer image first and add a reference image.",
      "Adjust tolerance if minor differences from compression are distracting.",
      "Inspect the red overlay against the submitted photo and aligned reference.",
    ],
    faq: [
      [
        "What does the changed percentage mean?",
        "It measures the fraction of assessed overlapping pixels that exceed the tolerance. Cropped-out areas are excluded. The percentage cannot identify the editing tool.",
      ],
      [
        "Why is the percentage missing?",
        "A comparison needs reliable alignment. Unrelated scenes, severe crops and very flat images can leave too few matching features.",
      ],
    ],
  },
  {
    mode: "document",
    slug: "pdf-signature-checker",
    name: "PDF signature checker",
    description:
      "Inspect embedded PDF digital signatures, signed byte coverage and revisions. Review certificate trust limits offline.",
    intro:
      "A PDF digital signature covers specific bytes of a document. Tracengine checks available signature evidence separately from trust in the signer.",
    steps: [
      "Upload the signed PDF without printing or re-exporting it.",
      "Review integrity checks and revision coverage.",
      "Check certificate trust separately and request the signed original if needed.",
    ],
    faq: [
      [
        "Does it verify handwritten signatures?",
        "No. An image of a handwritten signature has no embedded digital signature by itself.",
      ],
      [
        "Does a valid signature prove identity?",
        "Integrity and identity are separate questions. Trust depends on configured certificate roots. Offline checks do not establish current revocation status.",
      ],
    ],
  },
  {
    mode: "document",
    slug: "document-comparison",
    name: "Document comparison",
    description:
      "Compare drafts to find word additions, removals and PDF page changes. Supports PDF, DOCX, TXT and Markdown.",
    intro:
      "Document comparison uses extracted words and, for PDF pairs, rendered page evidence. This helps distinguish an altered sentence from a layout change.",
    steps: [
      "Upload your latest draft.",
      "Choose Add reference for comparison and select the older copy.",
      "Review word counts, excerpts and available page differences.",
    ],
    faq: [
      [
        "Does a word comparison include formatting?",
        "Whitespace and formatting are ignored in word comparisons. DOCX headers, embedded files and comments are outside coverage.",
      ],
      [
        "Why are some word counts withheld?",
        "If a page has no readable text the report avoids incomplete change counts. Check the OCR preview or supply a searchable copy.",
      ],
    ],
  },
  {
    mode: "code",
    slug: "source-code-comparison",
    name: "Source code comparison",
    description:
      "Compare source files or project ZIPs to find modified, added and removed files without executing the code.",
    intro:
      "Tracengine compares supplied snapshots and reports changes by file. Differences can identify where to start a code review.",
    steps: [
      "Choose the latest source file or project archive.",
      "Add a matching earlier file or ZIP as the reference.",
      "Review the changed paths and counts before inspecting the source.",
    ],
    faq: [
      [
        "Can I compare a public repository?",
        "Yes. Import a public GitHub snapshot and add an earlier ZIP as the reference. Private repositories can be supplied as local ZIP files.",
      ],
      [
        "Do changed files prove an AI assistant was used?",
        "No. They describe differences between snapshots. For line attribution, run a separate check with an Agent Trace record.",
      ],
    ],
  },
  {
    mode: "document",
    slug: "pdf-ocr",
    name: "Scanned PDF text reader",
    description:
      "Read English text from scanned PDF pages using server-side OCR. Check the recovered text alongside document evidence.",
    intro:
      "Optical character recognition converts visible letters on scanned pages into machine-readable text. Tracengine uses English OCR when a page lacks usable text.",
    steps: [
      "Upload a scanned PDF of up to 50 pages.",
      "Open Review OCR text if text was recovered.",
      "Check spellings and totals against the source before reusing any text.",
    ],
    faq: [
      [
        "Where is OCR text saved?",
        "The preview is returned to your browser. The JSON summary and saved scan history exclude OCR text.",
      ],
      [
        "Why is a preview incomplete?",
        "The preview is limited to the first 6,000 characters per recovered page. Low resolution, handwriting and unsupported languages may reduce recognition quality.",
      ],
    ],
  },
];
export const origin = new URL(
  process.env.NEXT_PUBLIC_SITE_URL || "http://localhost:8000",
).origin;
