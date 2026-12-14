// Finding a GPU that WebGPU can use for the model.

import { wait } from './wait.js';

/** A GPU that WebGPU can use ({ adapter, name }), or the reason there is none ({ reason }). */
export async function findGpu(forced) {
  if (!navigator.gpu) return { reason: 'this browser has no WebGPU' };
  try {
    const adapter = await Promise.race([navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }), wait(3000)]);
    if (!adapter) return { reason: 'no GPU is available to WebGPU' };
    const info = adapter.info ?? {};
    // A "fallback" adapter is the browser drawing on the CPU: slower than WebAssembly.
    if (info.isFallbackAdapter && !forced) return { reason: 'WebGPU has only a software renderer here' };
    return { adapter, name: info.description || [info.vendor, info.architecture].filter(Boolean).join(' ') };
  } catch (error) {
    return { reason: `WebGPU did not start (${error.message})` };
  }
}
