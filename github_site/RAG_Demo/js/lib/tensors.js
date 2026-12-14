// The int64 tensors the ONNX graphs take, for one sequence (batch size 1).

/** Token ids as a [1, n] int64 tensor. */
export const int64 = (ort, values) => new ort.Tensor('int64', BigInt64Array.from(values, BigInt), [1, values.length]);

/** An all-ones attention mask as a [1, length] int64 tensor. */
export const ones = (ort, length) => new ort.Tensor('int64', new BigInt64Array(length).fill(1n), [1, length]);
