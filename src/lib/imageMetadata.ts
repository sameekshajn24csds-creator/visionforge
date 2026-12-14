import { parse as parseExif } from 'exifr';

export type CameraMetadataStatus = 'found' | 'missing' | 'unavailable';

export type ImageMetadataResult = {
  cameraMetadata: CameraMetadataStatus;
  hasCameraMetadata: boolean;
  findings: string[];
  aiProvenanceReasons: string[];
};

type MetadataField = {
  key: string;
  value: string;
};

const AI_CREATOR_PATTERN =
  /\b(google|gemini|dall[\s-]?e|openai|midjourney|stable[\s-]+diffusion|firefly|ai)\b/i;
const DIGITAL_SOURCE_MARKERS = [
  'compositewithtrainedalgorithmicmedia',
  'trainedalgorithmicmedia',
];

function normalizeKey(key: string): string {
  return key.toLowerCase().replace(/[^a-z]/g, '');
}

function collectMetadataFields(value: unknown, parentKey = ''): MetadataField[] {
  if (typeof value === 'string' || typeof value === 'number') {
    return parentKey && String(value).trim()
      ? [{ key: parentKey, value: String(value).trim() }]
      : [];
  }
  if (Array.isArray(value)) {
    return value.flatMap((item) => collectMetadataFields(item, parentKey));
  }
  if (!value || typeof value !== 'object' || ArrayBuffer.isView(value) || value instanceof ArrayBuffer) {
    return [];
  }

  return Object.entries(value as Record<string, unknown>).flatMap(([key, child]) =>
    collectMetadataFields(child, key),
  );
}

function containsAscii(bytes: Uint8Array, marker: string): boolean {
  const expected = marker.toLowerCase();
  for (let start = 0; start <= bytes.length - expected.length; start += 1) {
    let matches = true;
    for (let offset = 0; offset < expected.length; offset += 1) {
      const byte = bytes[start + offset];
      const lowerByte = byte >= 65 && byte <= 90 ? byte + 32 : byte;
      if (lowerByte !== expected.charCodeAt(offset)) {
        matches = false;
        break;
      }
    }
    if (matches) return true;
  }
  return false;
}

export async function scanProvenanceMarkers(file: Blob): Promise<string[]> {
  let bytes: Uint8Array;
  try {
    bytes = new Uint8Array(await file.arrayBuffer());
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new Error(`Could not scan media bytes for provenance markers: ${message}`);
  }

  const findings: string[] = [];
  if (containsAscii(bytes, 'c2pa')) findings.push('C2PA manifest marker');
  if (containsAscii(bytes, 'jumb')) findings.push('JUMBF manifest marker');
  return findings;
}

export async function readImageMetadata(file: File): Promise<ImageMetadataResult> {
  const findings = new Set<string>();
  const aiProvenanceReasons = new Set<string>();
  let cameraMetadata: CameraMetadataStatus = 'missing';
  let hasCameraMetadata = false;

  try {
    const metadata: unknown = await parseExif(file, {
      exif: true,
      iptc: true,
      xmp: true,
    });
    const fields = collectMetadataFields(metadata);
    const make = fields.find(({ key }) => normalizeKey(key) === 'make')?.value;
    const model = fields.find(({ key }) => normalizeKey(key) === 'model')?.value;
    hasCameraMetadata = Boolean(make || model);
    cameraMetadata = hasCameraMetadata ? 'found' : 'missing';

    if (make) findings.add(`Camera Make: ${make}`);
    if (model) findings.add(`Camera Model: ${model}`);

    for (const field of fields) {
      const normalizedKey = normalizeKey(field.key);
      if (normalizedKey.endsWith('digitalsourcetype')) {
        const marker = DIGITAL_SOURCE_MARKERS.find((value) => field.value.toLowerCase().includes(value));
        if (marker) {
          findings.add(`DigitalSourceType: ${field.value}`);
          aiProvenanceReasons.add(`DigitalSourceType indicates ${marker}`);
        }
      }

      const isCreatorField =
        normalizedKey === 'software' ||
        normalizedKey.endsWith('creatortool') ||
        normalizedKey === 'credit';
      if (isCreatorField) {
        findings.add(`${field.key}: ${field.value}`);
        if (AI_CREATOR_PATTERN.test(field.value)) {
          aiProvenanceReasons.add(`${field.key} mentions AI-related software or creator: ${field.value}`);
        }
      }
    }
  } catch (error) {
    cameraMetadata = 'unavailable';
    findings.add('EXIF/IPTC/XMP metadata could not be read');
    console.error('Could not read image EXIF, IPTC, or XMP metadata:', error);
  }

  try {
    for (const marker of await scanProvenanceMarkers(file)) {
      findings.add(marker);
      aiProvenanceReasons.add(`${marker} found in file bytes`);
    }
  } catch (error) {
    findings.add('Embedded manifest bytes could not be scanned');
    console.error('Could not scan image bytes for C2PA/JUMBF markers:', error);
  }

  return {
    cameraMetadata,
    hasCameraMetadata,
    findings: [...findings],
    aiProvenanceReasons: [...aiProvenanceReasons],
  };
}
