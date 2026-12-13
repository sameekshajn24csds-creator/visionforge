import type { ImageClass } from '@/lib/imageClassifierConfig';

export type BenchmarkImageScore = {
  imageName: string;
  expected: ImageClass;
  aiScore: number;
};

export type BenchmarkMetrics = {
  rocAuc: number;
  bestThreshold: number;
  balancedAccuracyAtBestThreshold: number;
  accuracyAtBestThreshold: number;
};

type ThresholdMetrics = {
  threshold: number;
  balancedAccuracy: number;
  accuracy: number;
};

function measureThreshold(scores: BenchmarkImageScore[], threshold: number): ThresholdMetrics {
  let truePositives = 0;
  let trueNegatives = 0;
  let correct = 0;
  const positives = scores.filter(({ expected }) => expected === 'ai').length;
  const negatives = scores.length - positives;

  for (const score of scores) {
    const predictedAsAi = score.aiScore >= threshold;
    const isAi = score.expected === 'ai';
    if (predictedAsAi === isAi) correct += 1;
    if (isAi && predictedAsAi) truePositives += 1;
    if (!isAi && !predictedAsAi) trueNegatives += 1;
  }

  return {
    threshold,
    balancedAccuracy: (truePositives / positives + trueNegatives / negatives) / 2,
    accuracy: correct / scores.length,
  };
}

function calculateRocAuc(scores: BenchmarkImageScore[]): number {
  const sortedScores = [...scores].sort((left, right) => left.aiScore - right.aiScore);
  const positiveCount = scores.filter(({ expected }) => expected === 'ai').length;
  const negativeCount = scores.length - positiveCount;
  let positiveRankSum = 0;
  let rank = 1;

  for (let index = 0; index < sortedScores.length;) {
    let groupEnd = index + 1;
    while (
      groupEnd < sortedScores.length &&
      sortedScores[groupEnd].aiScore === sortedScores[index].aiScore
    ) {
      groupEnd += 1;
    }

    const averageRank = (rank + groupEnd) / 2;
    const positivesInTie = sortedScores
      .slice(index, groupEnd)
      .filter(({ expected }) => expected === 'ai').length;
    positiveRankSum += positivesInTie * averageRank;
    rank += groupEnd - index;
    index = groupEnd;
  }

  return (
    (positiveRankSum - (positiveCount * (positiveCount + 1)) / 2) /
    (positiveCount * negativeCount)
  );
}

export function calculateBenchmarkMetrics(scores: BenchmarkImageScore[]): BenchmarkMetrics {
  const positiveCount = scores.filter(({ expected }) => expected === 'ai').length;
  const negativeCount = scores.length - positiveCount;
  if (positiveCount === 0 || negativeCount === 0) {
    throw new Error('ROC AUC requires at least one real image and one AI image.');
  }
  if (scores.some(({ aiScore }) => !Number.isFinite(aiScore) || aiScore < 0 || aiScore > 1)) {
    throw new Error('The benchmark received an invalid AI score outside the 0–1 range.');
  }

  const uniqueScores = [...new Set(scores.map(({ aiScore }) => aiScore))].sort((left, right) => left - right);
  const thresholds = [0, ...uniqueScores];
  for (let index = 0; index < uniqueScores.length - 1; index += 1) {
    thresholds.push((uniqueScores[index] + uniqueScores[index + 1]) / 2);
  }
  const maximumScore = uniqueScores[uniqueScores.length - 1];
  thresholds.push(maximumScore + Math.max(Number.EPSILON, Math.abs(maximumScore) * Number.EPSILON));

  let best: ThresholdMetrics | undefined;
  for (const threshold of thresholds) {
    const measured = measureThreshold(scores, threshold);
    if (
      !best ||
      measured.balancedAccuracy > best.balancedAccuracy + 1e-12 ||
      (
        Math.abs(measured.balancedAccuracy - best.balancedAccuracy) <= 1e-12 &&
        (
          measured.accuracy > best.accuracy + 1e-12 ||
          (
            Math.abs(measured.accuracy - best.accuracy) <= 1e-12 &&
            measured.threshold < best.threshold
          )
        )
      )
    ) {
      best = measured;
    }
  }

  if (!best) throw new Error('Could not calculate benchmark metrics.');
  return {
    rocAuc: calculateRocAuc(scores),
    bestThreshold: best.threshold,
    balancedAccuracyAtBestThreshold: best.balancedAccuracy,
    accuracyAtBestThreshold: best.accuracy,
  };
}
