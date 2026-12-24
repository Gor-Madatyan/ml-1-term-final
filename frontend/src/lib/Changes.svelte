<script lang="ts">
  import { flip } from 'svelte/animate'
  import { prefersReducedMotion } from 'svelte/motion'
  import { LABELS, percent } from './features'
  import type { Passenger, Prediction, RatingField } from './types'

  interface Props {
    passenger: Passenger
    prediction: Prediction
    onapply: (change: Partial<Passenger>) => void
  }
  let { passenger, prediction, onapply }: Props = $props()

  const now = $derived(prediction.probability)
  /** Hide changes too small to show after rounding. */
  const changes = $derived(
    prediction.satisfied
      ? prediction.worst_changes.filter((c) => c.probability < now - 0.005).slice(0, 5)
      : prediction.best_changes.filter((c) => c.probability > now + 0.005).slice(0, 5),
  )
  const rated = (field: RatingField) => (passenger[field] === 0 ? 'n/a' : passenger[field])
</script>

<section>
  <h2>{prediction.satisfied ? 'What could lose them' : 'What could win them over'}</h2>
  <p class="note">
    The model's estimate after changing one rating. It reflects patterns in the survey, not proof of
    cause.
  </p>
  {#if changes.length}
    <ul>
      {#each changes as { field, value, probability } (field)}
        <li animate:flip={{ duration: prefersReducedMotion.current ? 0 : 350 }}>
          <span class="name">{LABELS[field]} from {rated(field)} to {value}</span>
          <span class="result">{percent(probability)}</span>
          <span class="bar" aria-hidden="true">
            <span class="fill" style:width={percent(probability)}></span>
            <span class="now" style:left={percent(now)}></span>
          </span>
          <button
            type="button"
            aria-label="Set {LABELS[field]} to {value}"
            onclick={() => onapply({ [field]: value })}>Set to {value}</button
          >
        </li>
      {/each}
    </ul>
    <p class="note key"><span></span> Where this passenger is now, {percent(now)}</p>
  {:else}
    <p class="empty">No single rating would move this passenger. Change the trip details instead.</p>
  {/if}
</section>

<style>
  .note {
    margin-top: 0.6rem;
  }

  ul {
    margin-top: 1rem;
  }

  li {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto auto;
    align-items: center;
    gap: 0.35rem 1rem;
    padding-block: 0.7rem;
    border-top: 1px solid var(--line);
  }

  .result {
    font-weight: 700;
    font-variant-numeric: tabular-nums;
  }

  .bar {
    grid-column: 1 / 3;
    grid-row: 2;
    position: relative;
    height: 10px;
    border-radius: 0 4px 4px 0;
    background: var(--track);
  }

  .fill {
    position: absolute;
    inset: 0 auto 0 0;
    border-radius: inherit;
    background: var(--blue);
    transition: width 0.6s cubic-bezier(0.2, 0.9, 0.3, 1);
  }

  .now,
  .key span {
    width: 3px;
    background: var(--ink);
    box-shadow: 0 0 0 2px var(--page);
  }

  .now {
    position: absolute;
    inset-block: -4px;
    transition: left 0.6s cubic-bezier(0.2, 0.9, 0.3, 1);
  }

  .key {
    display: flex;
    align-items: center;
    gap: 0.6rem;
  }

  .key span {
    height: 16px;
  }

  button {
    grid-column: 3;
    grid-row: 1 / 3;
    padding: 0.45rem 0.9rem;
    border: 1.5px solid var(--blue);
    border-radius: 12px;
    background: none;
    color: var(--blue);
    font-size: 0.9rem;
    transition:
      background 0.2s,
      color 0.2s;
  }

  button:hover {
    background: var(--blue);
    color: #fff;
  }

  .empty {
    margin-top: 1rem;
  }
</style>
