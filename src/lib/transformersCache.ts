export type TransformersEnvironment = {
  useBrowserCache: boolean;
  allowLocalModels: boolean;
};

function getErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function isCacheRelatedError(error: unknown): boolean {
  return /cache/i.test(getErrorMessage(error));
}

export async function loadWithBrowserCacheFallback<T>(
  env: TransformersEnvironment,
  load: () => Promise<T>,
): Promise<T> {
  let cacheOk = false;
  try {
    if (typeof caches === 'undefined') {
      throw new Error('The Cache API is unavailable in this environment.');
    }
    await caches.open('test');
    cacheOk = true;
  } catch (error) {
    env.useBrowserCache = false;
    env.allowLocalModels = false;
    console.warn('Browser cache is unavailable; loading the model without browser caching.', error);
  }

  if (cacheOk) env.useBrowserCache = true;

  try {
    return await load();
  } catch (error) {
    if (!isCacheRelatedError(error)) throw error;

    env.useBrowserCache = false;
    env.allowLocalModels = false;
    console.warn('Model loading failed with browser caching; retrying with caching disabled.', error);
    try {
      return await load();
    } catch (retryError) {
      throw new Error(
        `Browser cache load failed: ${getErrorMessage(error)}. Retry without browser cache failed: ${getErrorMessage(retryError)}`,
      );
    }
  }
}
