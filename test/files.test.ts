import { describe, expect, it } from 'vitest'
import { GPT_OSS_120B, GPT_OSS_20B } from '../src/engine/calibration'
import { estimateDecode } from '../src/engine/decode'
import { PUBLISHED_FILES, predictedGigabytes } from '../src/engine/files'
import { findHardware } from '../src/engine/hardware'
import { customModel, findModel } from '../src/engine/models'

describe('weights on a server take the space of the files people download', () => {
  it.each(PUBLISHED_FILES)('$model in $format is $gigabytes GB', (file) => {
    expect(Math.abs(predictedGigabytes(file) / file.gigabytes - 1)).toBeLessThan(0.01)
  })
})

it.each([[GPT_OSS_20B, 13.76], [GPT_OSS_120B, 65.2]])('$name keeps its attention in 16 bits, and is $1 GB', (model, gigabytes) => {
  const e = estimateDecode({ model, quant: 'fp4', format: 'mxfp4', hardware: findHardware('h100')!, units: 1, users: 1, context: 0 })
  expect(Math.abs(e.weightBytes / 1e9 / gigabytes - 1)).toBeLessThan(0.01)
})

it('reads the output layer but not the word table', () => {
  const small = estimateDecode({ model: findModel('8b')!, quant: 'fp4', hardware: findHardware('b200')!, units: 1, users: 1, context: 0 })
  expect(small.memorySeconds * small.effectiveBandwidth).toBeCloseTo(small.weightReadBytes, 0)
  expect(small.weightBytes - small.weightReadBytes).toBeCloseTo(128256 * 4096 * 2, -3)
})

it('gives a custom model tables between those of its neighbours, and never more than its weights', () => {
  expect(customModel(20).tableParams).toBeCloseTo(151936 * 5120, -3)
  for (const size of [1, 3, 700]) expect(2 * customModel(size).tableParams!).toBeLessThan(size * 1e9 * 0.4)
})
