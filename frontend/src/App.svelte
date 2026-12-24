<script lang="ts">
  import { onMount } from 'svelte'
  import { prefersReducedMotion, Tween } from 'svelte/motion'
  import { cubicOut } from 'svelte/easing'
  import { fly } from 'svelte/transition'
  import { getModel, getRealPassenger, getTreePath, predict } from './lib/api'
  import Cabin from './lib/Cabin.svelte'
  import Changes from './lib/Changes.svelte'
  import { percent, START } from './lib/features'
  import ModelReport from './lib/ModelReport.svelte'
  import PassengerForm from './lib/PassengerForm.svelte'
  import Sky from './lib/Sky.svelte'
  import TreePanel from './lib/TreePanel.svelte'
  import type { ModelInfo, Passenger, Prediction, TreePath } from './lib/types'

  let passenger = $state.raw<Passenger>(START)
  let prediction = $state.raw<Prediction | null>(null)
  let model = $state.raw<ModelInfo | null>(null)
  let path = $state.raw<TreePath | null>(null)
  let pathFailed = $state(false)
  let tree = $state(0)
  /** What a loaded test passenger really answered; null once anything is edited. */
  let actual = $state<boolean | null>(null)
  let offline = $state(false)
  let retries = $state(0)
  let heroVisible = $state(true)

  const shown = new Tween(0, { duration: 700, easing: cubicOut })
  const NO_VOTES: boolean[] = Array(200).fill(false)

  const votes = $derived(prediction?.votes ?? NO_VOTES)
  const yes = $derived(votes.filter(Boolean).length)
  const probability = $derived(prediction?.probability ?? 0.5)
  const verdict = $derived(
    !prediction
      ? 'Will this passenger be satisfied?'
      : prediction.satisfied
        ? 'This passenger is probably satisfied'
        : 'This passenger is probably not satisfied',
  )

  /** Run a request shortly after the last change, dropping any older one. */
  function latest(run: (signal: AbortSignal) => Promise<void>, onerror: () => void) {
    const controller = new AbortController()
    const timer = setTimeout(() => {
      run(controller.signal).catch(() => {
        if (!controller.signal.aborted) onerror()
      })
    }, 60)
    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }

  $effect(() => {
    void retries
    const current = passenger
    return latest(
      async (signal) => {
        prediction = await predict(current, signal)
        offline = false
        shown.set(prediction.probability, prefersReducedMotion.current ? { duration: 0 } : undefined)
      },
      () => (offline = true),
    )
  })

  $effect(() => {
    void retries
    const current = passenger
    const index = tree
    return latest(
      async (signal) => {
        path = await getTreePath(index, current, signal)
        pathFailed = false
      },
      () => {
        path = null
        pathFailed = true
      },
    )
  })

  async function loadModel() {
    try {
      model = await getModel()
    } catch {
      offline = true
    }
  }
  onMount(loadModel)

  function retry() {
    retries += 1
    if (!model) void loadModel()
  }

  function change(update: Partial<Passenger>) {
    passenger = { ...passenger, ...update }
    actual = null
  }

  async function loadReal() {
    try {
      const real = await getRealPassenger()
      passenger = real.passenger
      actual = real.satisfied
    } catch {
      offline = true
    }
  }

  function watchHero(element: HTMLElement) {
    const observer = new IntersectionObserver(([entry]) => (heroVisible = entry!.isIntersecting))
    observer.observe(element)
    return () => observer.disconnect()
  }
</script>

{#if !heroVisible && prediction}
  <div class="strip" transition:fly={{ y: -60, duration: prefersReducedMotion.current ? 0 : 300 }}>
    <span class="strip-text">{verdict}</span>
    <span class="strip-bar" aria-hidden="true"><span style:width={percent(shown.current)}></span></span>
    <strong>{percent(shown.current)}</strong>
  </div>
{/if}

<header class="hero">
  <Sky mood={probability} />
  <div class="verdict" {@attach watchHero}>
    <h1 aria-live="polite">{verdict}</h1>
    {#if prediction}
      <p>
        <strong>{percent(shown.current)}</strong> chance of being satisfied. {yes} of {votes.length} trees
        vote for it.
      </p>
    {/if}
    <div class="actions">
      <button type="button" onclick={loadReal}>Load a real passenger</button>
      {#if actual !== null && prediction}
        <p class="actual" in:fly={{ x: -12, duration: prefersReducedMotion.current ? 0 : 300 }}>
          They answered “{actual ? 'satisfied' : 'neutral or dissatisfied'}”, so the forest got it
          <strong>{actual === prediction.satisfied ? 'right' : 'wrong'}</strong>.
        </p>
      {/if}
    </div>
  </div>
  <div class="plane">
    <Cabin {votes} selected={tree} turbulence={1 - probability} onselect={(t) => (tree = t)} />
  </div>
</header>

<main>
  {#if offline}
    <div class="offline" role="alert">
      <p>The prediction service is not answering. Check that the API is running, then try again.</p>
      <button type="button" onclick={retry}>Try again</button>
    </div>
  {/if}

  <div class="legend">
    <p><span class="seat yes"></span>Votes satisfied</p>
    <p><span class="seat"></span>Votes neutral or dissatisfied</p>
    <p class="note">Each seat is one of the forest's 200 trees. Select a seat to see how it decided.</p>
  </div>

  <div class="columns">
    <PassengerForm {passenger} onchange={change} />
    <div class="side">
      <TreePanel {path} failed={pathFailed} {tree} trees={votes.length} onselect={(t) => (tree = t)} />
      {#if prediction}
        <Changes {passenger} {prediction} onapply={change} />
      {/if}
    </div>
  </div>

  {#if model}
    <ModelReport {model} />
  {/if}
</main>

<style>
  .hero {
    position: relative;
    overflow: hidden;
    color: #fff;
  }

  .verdict {
    position: relative;
    z-index: 1;
    padding: clamp(1.5rem, 3.2vw, 3rem) max(var(--gutter), calc((100% - 1500px) / 2 + var(--gutter))) 0;
    pointer-events: none;
  }

  .verdict button {
    pointer-events: auto;
  }

  h1 {
    max-width: 7.6em;
    font-size: clamp(3rem, 6.2vw, 5.6rem);
    font-weight: 800;
    line-height: 0.9;
    letter-spacing: -0.01em;
  }

  .verdict > p {
    margin-top: 0.9rem;
    font-size: 1.1rem;
    font-variant-numeric: tabular-nums;
  }

  .actions {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.7rem 1.1rem;
    max-width: 44vw;
    min-height: 3rem;
    margin-top: 1rem;
  }

  .actions button,
  .offline button {
    padding: 0.65rem 1.2rem;
    border: 0;
    border-radius: 14px;
    background: var(--marigold);
    color: var(--ink);
    font-weight: 700;
    transition: background 0.2s;
  }

  .actions button:hover,
  .offline button:hover {
    background: #ffc53d;
  }

  .actual {
    max-width: 20rem;
    font-size: 0.95rem;
  }

  .plane {
    position: relative;
    margin-top: clamp(-21rem, -21.5vw, -4rem);
  }

  main {
    display: grid;
    gap: clamp(2.5rem, 5vw, 4.5rem);
    max-width: 1500px;
    margin-inline: auto;
    padding: 1.4rem var(--gutter) 5rem;
  }

  .legend {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem 1.8rem;
    font-size: 0.9rem;
  }

  .legend p {
    display: flex;
    align-items: center;
    gap: 0.6rem;
  }

  .seat {
    width: 15px;
    height: 17px;
    border: 2px solid var(--cabin-line);
    border-radius: 4px;
  }

  .seat.yes {
    border-color: #b87900;
    background: var(--marigold);
  }

  .offline {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    padding: 1rem 1.2rem;
    border-left: 6px solid var(--red);
    background: var(--surface);
  }

  .columns {
    display: grid;
    grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr);
    align-items: start;
    gap: 3rem clamp(2rem, 5vw, 5rem);
  }

  .side {
    display: grid;
    gap: 2.5rem;
  }

  .strip {
    position: fixed;
    inset: 0 0 auto;
    z-index: 10;
    display: flex;
    align-items: center;
    gap: 1.2rem;
    padding: 0.7rem var(--gutter);
    background: var(--ink);
    color: #fff;
    font-variant-numeric: tabular-nums;
  }

  .strip-text {
    font-family: var(--display);
    font-size: 1.35rem;
    font-weight: 700;
    line-height: 1;
  }

  .strip-bar {
    flex: 1;
    height: 8px;
    border-radius: 0 4px 4px 0;
    background: #33486c;
  }

  .strip-bar span {
    display: block;
    height: 100%;
    border-radius: inherit;
    background: var(--marigold);
  }

  @media (max-width: 960px) {
    .columns {
      grid-template-columns: minmax(0, 1fr);
    }

    .actions {
      max-width: none;
    }

    .plane {
      margin-top: -8rem;
    }
  }
</style>
