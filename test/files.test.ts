import { describe, expect, it } from 'vitest'
import { estimateDecode } from '../src/engine/decode'
import { PUBLISHED_FILES, type PublishedFile } from '../src/engine/files'
import { findHardware } from '../src/engine/hardware'
import { customModel, findModel } from '../src/engine/models'

/** A chip that people run each format on. */
const CHIP: Record<PublishedFile['format'], string> = { nvfp4: 'b200', mxfp4: 'mi355x', awq: 'h100', fp8: 'h100' }

const setup = (model: string, gpu: string, quant: 'fp4' | 'fp8') =>
  estimateDecode({ model: findModel(model)!, quant, hardware: findHardware(gpu)!, units: 1, users: 1, context: 0 })

describe('weights on a server take the space of the files people download', () => {
  it.each(PUBLISHED_FILES)('$model in $format is $gigabytes GB', ({ model, format, gigabytes }) => {
    const { weightBytes } = setup(model, CHIP[format], format === 'fp8' ? 'fp8' : 'fp4')
    expect(Math.abs(weightBytes / 1e9 / gigabytes - 1)).toBeLessThan(0.01)
  })
})

it('reads the output layer but not the word table', () => {
  const small = setup('8b', 'b200', 'fp4')
  const read = small.memorySeconds * small.effectiveBandwidth
  expect(small.weightBytes - read).toBeCloseTo(128256 * 4096 * 2, -3)
})

it('gives a custom model tables between those of its neighbours, and never more than its weights', () => {
  expect(customModel(20).tableParams).toBeCloseTo(151936 * 5120, -3)
  for (const size of [1, 3, 700]) expect(2 * customModel(size).tableParams!).toBeLessThan(size * 1e9 * 0.4)
})
