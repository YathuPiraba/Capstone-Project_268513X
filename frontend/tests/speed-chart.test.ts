import { mount, type VueWrapper } from '@vue/test-utils'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import SpeedChart from '../src/SpeedChart.vue'
import type { Observation } from '../src/api'

const { setOption } = vi.hoisted(() => ({ setOption: vi.fn() }))
vi.mock('echarts/core', () => ({
  use: vi.fn(),
  init: () => ({ setOption, dispatchAction: vi.fn(), resize: vi.fn(), dispose: vi.fn() }),
}))

let wrapper: VueWrapper | undefined
let notifyResize: (() => void) | undefined
const observation = (speed_mph: number | null): Observation => ({
  sensor_id: '773869', timestamp: '2012-06-04T04:40:00', speed_mph,
})

beforeEach(() => {
  setOption.mockClear()
  vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockReturnValue(400)
  vi.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockReturnValue(270)
  vi.stubGlobal('ResizeObserver', class {
    constructor(callback: () => void) { notifyResize = callback }
    observe() {}
    disconnect() {}
  })
})

afterEach(() => {
  wrapper?.unmount()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

it('retains a 0–70 mph chart with recorded zeros and missing observations', async () => {
  wrapper = mount(SpeedChart, { props: { history: [observation(0), observation(0)] } })
  expect(setOption.mock.lastCall![0].yAxis).toMatchObject({ min: 0, max: 70 })
  expect(setOption.mock.lastCall![0].series[0].data.map((item: [number, number]) => item[1])).toEqual([0, 0])
  await wrapper.setProps({ history: [observation(null)] })
  expect(setOption.mock.lastCall![0].yAxis).toMatchObject({ min: 0, max: 70 })
  expect(setOption.mock.lastCall![0].series[0].data[0][1]).toBeNull()
})

it('extends the axis outward for displayed observations, predictions and actuals without clipping', async () => {
  const prediction = -14.014575958251953
  const actual = 99.21343994140625
  const marker = { target: '2012-06-04T05:10:00', prediction, actual: null }
  wrapper = mount(SpeedChart, { props: { history: [observation(72.5)], marker } })
  expect(setOption.mock.lastCall![0].yAxis).toMatchObject({ min: -20, max: 80 })
  expect(setOption.mock.lastCall![0].series[0].data[0][1]).toBe(72.5)
  expect(setOption.mock.lastCall![0].series[1].data[0][1]).toBe(prediction)
  expect(setOption.mock.lastCall![0].series[2].data).toEqual([])
  await wrapper.setProps({ marker: { ...marker, actual } })
  expect(setOption.mock.lastCall![0].yAxis).toMatchObject({ min: -20, max: 100 })
  expect(setOption.mock.lastCall![0].series[2].data[0][1]).toBe(actual)
})

it('waits for a nonzero visible chart container before initialization', () => {
  const width = vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockReturnValue(0)
  wrapper = mount(SpeedChart, { props: { history: [observation(42)] } })
  expect(setOption).not.toHaveBeenCalled()
  width.mockReturnValue(400)
  notifyResize?.()
  expect(setOption).toHaveBeenCalledTimes(1)
})
