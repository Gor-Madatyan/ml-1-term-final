import type { Field, NumberField, Passenger, PathStep, RatingField } from './types'

export const LABELS: Record<Field, string> = {
  customer_type: 'Customer',
  travel_type: 'Trip',
  travel_class: 'Class',
  age: 'Age',
  flight_distance: 'Flight distance',
  departure_delay: 'Departure delay',
  wifi: 'Wifi',
  time_convenience: 'Convenient flight time',
  online_booking: 'Online booking',
  gate_location: 'Gate location',
  food_and_drink: 'Food and drink',
  online_boarding: 'Online boarding',
  seat_comfort: 'Seat comfort',
  entertainment: 'Entertainment',
  onboard_service: 'On-board service',
  leg_room: 'Leg room',
  baggage_handling: 'Baggage handling',
  checkin_service: 'Check-in',
  inflight_service: 'Inflight service',
  cleanliness: 'Cleanliness',
}

export const RATING_GROUPS: { title: string; fields: RatingField[] }[] = [
  {
    title: 'Before the flight',
    fields: ['online_booking', 'checkin_service', 'online_boarding', 'gate_location', 'time_convenience'],
  },
  {
    title: 'In the cabin',
    fields: ['wifi', 'entertainment', 'seat_comfort', 'leg_room', 'food_and_drink', 'cleanliness'],
  },
  {
    title: 'Service',
    fields: ['onboard_service', 'inflight_service', 'baggage_handling'],
  },
]

/** Ratings where the survey commonly has 0, meaning "not applicable". */
export const CAN_BE_NA: ReadonlySet<Field> = new Set<Field>([
  'wifi',
  'time_convenience',
  'online_booking',
  'food_and_drink',
  'online_boarding',
  'leg_room',
])

export const CHOICES = {
  travel_type: [
    { value: 'Business travel', label: 'Business' },
    { value: 'Personal Travel', label: 'Personal' },
  ],
  travel_class: [
    { value: 'Business', label: 'Business' },
    { value: 'Eco Plus', label: 'Eco Plus' },
    { value: 'Eco', label: 'Eco' },
  ],
  customer_type: [
    { value: 'Loyal Customer', label: 'Loyal' },
    { value: 'disloyal Customer', label: 'Not loyal' },
  ],
} as const

/** `max` is the API limit; `sliderMax` keeps the slider useful for rare long delays. */
export const NUMBERS: Record<NumberField, { min: number; max: number; sliderMax: number; unit: string }> = {
  age: { min: 7, max: 85, sliderMax: 85, unit: 'years' },
  flight_distance: { min: 31, max: 4983, sliderMax: 4983, unit: 'miles' },
  departure_delay: { min: 0, max: 1592, sliderMax: 240, unit: 'min' },
}

export const START: Passenger = {
  customer_type: 'Loyal Customer',
  travel_type: 'Business travel',
  travel_class: 'Eco',
  age: 42,
  flight_distance: 850,
  departure_delay: 0,
  online_booking: 3,
  checkin_service: 3,
  online_boarding: 4,
  gate_location: 3,
  time_convenience: 3,
  wifi: 4,
  entertainment: 4,
  seat_comfort: 4,
  leg_room: 3,
  food_and_drink: 3,
  cleanliness: 3,
  onboard_service: 4,
  inflight_service: 4,
  baggage_handling: 4,
}

export const percent = (share: number) => `${Math.round(share * 100)}%`

/** The condition a tree checked, such as "4 or more". */
export function describeStep({ field, op, value }: PathStep): string {
  if (typeof value === 'string') {
    const choices: readonly { value: string; label: string }[] = CHOICES[field as keyof typeof CHOICES]
    const matching = choices.filter((choice) => (choice.value === value) === (op === 'is'))
    return matching.map((choice) => choice.label).join(' or ')
  }
  if (op === 'is') return 'not applicable'
  if (op === 'is_not') return 'was rated'
  const shown = value.toLocaleString('en')
  const unit = field in NUMBERS && field !== 'age' ? ` ${NUMBERS[field as NumberField].unit}` : ''
  return op === 'at_least' ? `${shown}${unit} or more` : `${shown}${unit} or less`
}
