"""Request schema, and the mapping from API field names to dataset columns."""

from typing import Annotated, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

# 0 means "not applicable" in the dataset.
Rating = Annotated[int, Field(ge=0, le=5)]

RATING_COLUMNS = {
    "wifi": "Inflight wifi service",
    "time_convenience": "Departure/Arrival time convenient",
    "online_booking": "Ease of Online booking",
    "gate_location": "Gate location",
    "food_and_drink": "Food and drink",
    "online_boarding": "Online boarding",
    "seat_comfort": "Seat comfort",
    "entertainment": "Inflight entertainment",
    "onboard_service": "On-board service",
    "leg_room": "Leg room service",
    "baggage_handling": "Baggage handling",
    "checkin_service": "Checkin service",
    "inflight_service": "Inflight service",
    "cleanliness": "Cleanliness",
}
COLUMNS = {
    "customer_type": "Customer Type",
    "travel_type": "Type of Travel",
    "travel_class": "Class",
    "age": "Age",
    "flight_distance": "Flight Distance",
    "departure_delay": "Departure Delay in Minutes",
    **RATING_COLUMNS,
}
FIELDS = {column: field for field, column in COLUMNS.items()}


class Passenger(BaseModel):
    """Numeric limits are the ranges seen in the train split."""

    model_config = ConfigDict(extra="forbid")

    customer_type: Literal["Loyal Customer", "disloyal Customer"]
    travel_type: Literal["Business travel", "Personal Travel"]
    travel_class: Literal["Business", "Eco Plus", "Eco"]
    age: int = Field(ge=7, le=85)
    flight_distance: int = Field(ge=31, le=4983)
    departure_delay: int = Field(ge=0, le=1592)
    wifi: Rating
    time_convenience: Rating
    online_booking: Rating
    gate_location: Rating
    food_and_drink: Rating
    online_boarding: Rating
    seat_comfort: Rating
    entertainment: Rating
    onboard_service: Rating
    leg_room: Rating
    baggage_handling: Rating
    checkin_service: Rating
    inflight_service: Rating
    cleanliness: Rating

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([self.model_dump()]).rename(columns=COLUMNS)
