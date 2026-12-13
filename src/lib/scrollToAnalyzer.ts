export function scrollToAnalyzer(): void {
  document.getElementById('analyzer')?.scrollIntoView({
    behavior: 'smooth',
    block: 'start',
  });
}
