<script lang="ts">
  import { CAN_BE_NA, CHOICES, LABELS, NUMBERS, RATING_GROUPS } from './features'
  import type { NumberField, Passenger } from './types'

  let { passenger, onchange }: { passenger: Passenger; onchange: (change: Partial<Passenger>) => void } =
    $props()

  const choiceFields = Object.keys(CHOICES) as (keyof typeof CHOICES)[]
  const numberFields = Object.keys(NUMBERS) as NumberField[]

  function setNumber(field: NumberField, input: HTMLInputElement) {
    const { min, max } = NUMBERS[field]
    const value = Math.round(input.valueAsNumber)
    if (Number.isFinite(value)) onchange({ [field]: Math.min(max, Math.max(min, value)) })
    // Show the accepted value even when it did not change.
    input.value = String(passenger[field])
  }
</script>

<form onsubmit={(event) => event.preventDefault()}>
  <section>
    <h3>The trip</h3>
    <div class="trip">
      {#each choiceFields as field (field)}
        <fieldset class="row">
          <legend>{LABELS[field]}</legend>
          <div class="segments">
            {#each CHOICES[field] as { value, label } (value)}
              <label class="segment wide">
                <input
                  type="radio"
                  name={field}
                  {value}
                  checked={passenger[field] === value}
                  onchange={() => onchange({ [field]: value })}
                />
                <span>{label}</span>
              </label>
            {/each}
          </div>
        </fieldset>
      {/each}
      {#each numberFields as field (field)}
        {const { min, max, sliderMax, unit } = $derived(NUMBERS[field])}
        <div class="row">
          <label for={field}>{LABELS[field]}</label>
          <div class="number">
            <input
              type="range"
              aria-label={LABELS[field]}
              {min}
              max={sliderMax}
              value={passenger[field]}
              style:--fill="{((Math.min(passenger[field], sliderMax) - min) / (sliderMax - min)) * 100}%"
              oninput={(event) => onchange({ [field]: event.currentTarget.valueAsNumber })}
            />
            <input
              id={field}
              type="number"
              {min}
              {max}
              value={passenger[field]}
              onchange={(event) => setNumber(field, event.currentTarget)}
            />
            <span class="unit">{unit}</span>
          </div>
        </div>
      {/each}
    </div>
  </section>

  {#each RATING_GROUPS as { title, fields } (title)}
    <section>
      <h3>{title}</h3>
      {#each fields as field (field)}
        <fieldset class="row">
          <legend>{LABELS[field]}</legend>
          <div class="segments">
            {#each [1, 2, 3, 4, 5] as value (value)}
              <label class={['segment', value <= passenger[field] && 'filled']}>
                <input
                  type="radio"
                  name={field}
                  {value}
                  checked={passenger[field] === value}
                  onchange={() => onchange({ [field]: value })}
                />
                <span>{value}</span>
              </label>
            {/each}
            {#if CAN_BE_NA.has(field) || passenger[field] === 0}
              <label class="segment na">
                <input
                  type="radio"
                  name={field}
                  value={0}
                  checked={passenger[field] === 0}
                  onchange={() => onchange({ [field]: 0 })}
                />
                <span title="Not applicable">n/a</span>
              </label>
            {/if}
          </div>
        </fieldset>
      {/each}
    </section>
  {/each}
</form>

<style>
  form {
    display: grid;
    gap: 2.5rem;
  }

  h3 {
    margin-bottom: 0.6rem;
  }

  .row {
    display: grid;
    grid-template-columns: minmax(9rem, 13rem) minmax(0, 1fr);
    align-items: center;
    gap: 0.4rem 1rem;
    padding-block: 0.45rem;
    border-top: 1px solid var(--line);
  }

  /* A floated legend takes part in the grid like any other element. */
  legend {
    float: left;
    padding: 0;
  }

  .segments {
    display: flex;
    gap: 3px;
  }

  .segment {
    position: relative;
    width: 2.6rem;
  }

  .segment.wide {
    width: auto;
  }

  .segment input {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    margin: 0;
    opacity: 0;
    cursor: pointer;
  }

  .segment span {
    display: grid;
    place-items: center;
    height: 2.2rem;
    padding-inline: 0.4rem;
    border-radius: 4px;
    background: var(--track);
    font-size: 0.9rem;
    transition:
      background 0.2s,
      color 0.2s,
      transform 0.25s cubic-bezier(0.34, 1.7, 0.5, 1);
  }

  .segment.wide span {
    padding-inline: 1rem;
  }

  .segment:first-child span {
    border-radius: 12px 4px 4px 12px;
  }

  .segment:last-child span,
  .segment:nth-child(5) span {
    border-radius: 4px 12px 12px 4px;
  }

  .segment.na {
    margin-left: 0.5rem;
  }

  .segment.na span {
    border-radius: 12px;
    background: none;
    box-shadow: inset 0 0 0 1px var(--line);
    color: var(--ink-soft);
  }

  .segment.filled span {
    background: #b9d5ef;
  }

  .segment:hover span {
    background: #a3c8ea;
    color: var(--ink);
  }

  .segment input:checked + span {
    background: var(--blue);
    color: #fff;
    font-weight: 700;
    transform: scaleY(1.12);
  }

  .segment input:focus-visible + span {
    outline: 3px solid var(--marigold);
    outline-offset: 2px;
  }

  .number {
    display: grid;
    grid-template-columns: minmax(4rem, 1fr) 4.6rem 3rem;
    align-items: center;
    gap: 0.8rem;
  }

  input[type='number'] {
    width: 100%;
    padding: 0.3rem 0.5rem;
    border: 1px solid var(--line);
    border-radius: 8px;
    background: var(--surface);
    text-align: right;
    appearance: textfield;
  }

  input[type='number']::-webkit-inner-spin-button {
    display: none;
  }

  .unit {
    font-size: 0.85rem;
    color: var(--ink-soft);
  }

  input[type='range'] {
    width: 100%;
    height: 1.8rem;
    margin: 0;
    appearance: none;
    background: linear-gradient(var(--blue), var(--blue)) left center / var(--fill) 6px no-repeat,
      linear-gradient(var(--track), var(--track)) center / 100% 6px no-repeat;
    cursor: grab;
  }

  input[type='range']::-webkit-slider-thumb {
    appearance: none;
    width: 22px;
    height: 22px;
    border: 3px solid #fff;
    border-radius: 50%;
    background: var(--blue);
    box-shadow: 0 1px 5px rgb(16 35 63 / 0.4);
  }

  input[type='range']::-moz-range-thumb {
    width: 17px;
    height: 17px;
    border: 3px solid #fff;
    border-radius: 50%;
    background: var(--blue);
    box-shadow: 0 1px 5px rgb(16 35 63 / 0.4);
  }

  @media (max-width: 560px) {
    .row {
      grid-template-columns: minmax(0, 1fr);
      padding-block: 0.7rem;
    }
  }
</style>
