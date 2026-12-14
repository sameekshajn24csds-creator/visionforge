function getSentenceLengths(text: string): number[] {
  return text
    .split(/[.!?]+\s*|\n+/)
    .map((sentence) => sentence.trim())
    .filter(Boolean)
    .map((sentence) => sentence.split(/\s+/).length);
}

function getCoefficientOfVariation(values: number[]): number {
  if (values.length < 2) return 0;
  const mean = values.reduce((total, value) => total + value, 0) / values.length;
  if (mean === 0) return 0;
  const variance = values.reduce((total, value) => total + (value - mean) ** 2, 0) / values.length;
  return Math.sqrt(variance) / mean;
}

export function calculateSentenceVariation(text: string): number {
  return Math.min(1, getCoefficientOfVariation(getSentenceLengths(text))) * 100;
}

export function estimateAiTextScore(text: string): number {
  const sentenceLengths = getSentenceLengths(text);
  const coefficientOfVariation = getCoefficientOfVariation(sentenceLengths);
  const lengthVariationScore = sentenceLengths.length > 1
    ? 1 - Math.min(1, coefficientOfVariation / 0.8)
    : 0.5;

  const words = text.toLowerCase().match(/\b[\p{L}\p{N}']+\b/gu) ?? [];
  const phraseCounts = new Map<string, number>();
  for (let index = 0; index <= words.length - 3; index += 1) {
    const phrase = words.slice(index, index + 3).join(' ');
    phraseCounts.set(phrase, (phraseCounts.get(phrase) ?? 0) + 1);
  }

  const totalPhrases = Math.max(0, words.length - 2);
  const repeatedPhrases = [...phraseCounts.values()].reduce(
    (total, count) => total + Math.max(0, count - 1),
    0,
  );
  const repeatedPhraseScore = totalPhrases === 0
    ? 0
    : Math.min(1, repeatedPhrases / totalPhrases * 6);

  return Math.min(1, Math.max(0, lengthVariationScore * 0.65 + repeatedPhraseScore * 0.35));
}
