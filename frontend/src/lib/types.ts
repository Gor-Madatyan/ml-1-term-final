export type RatingField =
  | 'wifi'
  | 'time_convenience'
  | 'online_booking'
  | 'gate_location'
  | 'food_and_drink'
  | 'online_boarding'
  | 'seat_comfort'
  | 'entertainment'
  | 'onboard_service'
  | 'leg_room'
  | 'baggage_handling'
  | 'checkin_service'
  | 'inflight_service'
  | 'cleanliness'

export type NumberField = 'age' | 'flight_distance' | 'departure_delay'

export type Passenger = {
  customer_type: 'Loyal Customer' | 'disloyal Customer'
  travel_type: 'Business travel' | 'Personal Travel'
  travel_class: 'Business' | 'Eco Plus' | 'Eco'
} & Record<NumberField | RatingField, number>

export type Field = keyof Passenger

export interface Change {
  field: RatingField
  value: number
  probability: number
}

export interface Prediction {
  probability: number
  satisfied: boolean
  votes: boolean[]
  best_changes: Change[]
  worst_changes: Change[]
}

export interface PathStep {
  field: Field
  op: 'is' | 'is_not' | 'at_least' | 'at_most'
  value: string | number
  satisfied_share: number
}

export interface TreePath {
  tree: number
  satisfied: boolean
  start_share: number
  leaf_passengers: number
  steps: PathStep[]
}

export interface ModelInfo {
  trees: number
  metrics: {
    accuracy: number
    f1: number
    roc_auc: number
    test_rows: number
    train_rows: number
    confusion: {
      true_negatives: number
      false_positives: number
      false_negatives: number
      true_positives: number
    }
  }
  importance: { field: Field; importance: number }[]
}

export interface RealPassenger {
  passenger: Passenger
  satisfied: boolean
}
