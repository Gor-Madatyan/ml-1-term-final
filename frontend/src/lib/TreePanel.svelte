<script lang="ts">
  import { describeStep, LABELS, percent } from './features'
  import type { TreePath } from './types'

  interface Props {
    path: TreePath | null
    failed: boolean
    tree: number
    trees: number
    onselect: (tree: number) => void
  }
  let { path, failed, tree, trees, onselect }: Props = $props()
</script>

<section>
  <header>
    <h2>Tree {tree + 1}</h2>
    <div class="buttons">
      <button type="button" onclick={() => onselect((tree + trees - 1) % trees)}>Previous</button>
      <button type="button" onclick={() => onselect((tree + 1) % trees)}>Next</button>
    </div>
  </header>

  {#if path}
    <p>
      Votes <strong>{path.satisfied ? 'satisfied' : 'neutral or dissatisfied'}</strong> after {path.steps
        .length} questions. Bars show how many of its training passengers at that point were satisfied.
    </p>
    <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
    <div class="steps" tabindex="0" role="region" aria-label="Questions tree {tree + 1} asked">
      {#key path.tree}
        <ol>
          <li>
            <span>Everyone</span>
            <span class="share">{percent(path.start_share)}</span>
            <span class="bar"><span style:width={percent(path.start_share)}></span></span>
          </li>
          {#each path.steps as step, i (i)}
            <li style:--delay="{Math.min(i, 12) * 45}ms">
              <span>{LABELS[step.field]}: <strong>{describeStep(step)}</strong></span>
              <span class="share">{percent(step.satisfied_share)}</span>
              <span class="bar"><span style:width={percent(step.satisfied_share)}></span></span>
            </li>
          {/each}
        </ol>
      {/key}
    </div>
  {:else if failed}
    <p>This tree could not be loaded. Pick another seat, or change the passenger to try again.</p>
  {/if}
</section>

<style>
  section {
    padding: 1.6rem;
    border-radius: 28px 28px 28px 6px;
    background: var(--cabin);
    color: #e6edf8;
    min-height: 12rem;
  }

  header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1rem;
    margin-bottom: 0.7rem;
  }

  h2,
  strong {
    color: #fff;
  }

  p {
    font-size: 0.9rem;
  }

  .buttons {
    display: flex;
    gap: 0.4rem;
  }

  button {
    padding: 0.35rem 0.8rem;
    border: 1px solid var(--cabin-line);
    border-radius: 12px;
    background: none;
    font-size: 0.85rem;
    transition: background 0.2s;
  }

  button:hover {
    background: #274072;
  }

  .steps {
    max-height: 21rem;
    margin-top: 1rem;
    padding-right: 0.8rem;
    overflow-y: auto;
    scrollbar-color: var(--cabin-line) transparent;
    scrollbar-width: thin;
  }

  li {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 2.8rem 5.5rem;
    align-items: center;
    gap: 0.8rem;
    padding-block: 0.4rem;
    font-size: 0.88rem;
    animation: reveal 0.35s var(--delay, 0ms) backwards;
  }

  .share {
    text-align: right;
    font-variant-numeric: tabular-nums;
  }

  .bar {
    height: 8px;
    border-radius: 0 4px 4px 0;
    background: #2a3f6b;
  }

  .bar span {
    display: block;
    height: 100%;
    border-radius: inherit;
    background: var(--marigold);
    transition: width 0.4s;
  }

  @keyframes reveal {
    from {
      opacity: 0;
      transform: translateX(-14px);
    }
  }
</style>
