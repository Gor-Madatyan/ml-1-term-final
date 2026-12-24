<script lang="ts">
  import { LABELS, percent } from './features'
  import type { ModelInfo } from './types'

  let { model }: { model: ModelInfo } = $props()

  const count = (n: number) => n.toLocaleString('en')
  const c = $derived(model.metrics.confusion)
  const groups = $derived([
    { name: 'Satisfied passengers', right: c.true_positives, wrong: c.false_negatives },
    { name: 'Neutral or dissatisfied passengers', right: c.true_negatives, wrong: c.false_positives },
  ])
  const top = $derived(model.importance.slice(0, 8))
  const largest = $derived(top[0]?.importance ?? 1)
</script>

<section>
  <div>
    <h2>How often it is right</h2>
    <p class="lead">
      The forest learned from {count(model.metrics.train_rows)} passengers. On {count(
        model.metrics.test_rows,
      )} it had never seen, it was right {(model.metrics.accuracy * 100).toFixed(1)}% of the time.
    </p>
    <p class="legend"><span class="right"></span>Right <span class="wrong"></span>Wrong</p>
    {#each groups as { name, right, wrong } (name)}
      <div class="group">
        <p>{name}</p>
        <div class="split" aria-hidden="true">
          <span class="right" style:flex={right} title="{count(right)} right"></span>
          <span class="wrong" style:flex={wrong} title="{count(wrong)} wrong"></span>
        </div>
        <p class="note">
          {count(right)} right, {count(wrong)} wrong ({((wrong / (right + wrong)) * 100).toFixed(1)}%)
        </p>
      </div>
    {/each}
    <dl>
      <div><dt>F1, satisfied</dt><dd>{model.metrics.f1.toFixed(3)}</dd></div>
      <div><dt>ROC-AUC</dt><dd>{model.metrics.roc_auc.toFixed(3)}</dd></div>
    </dl>
  </div>

  <div>
    <h2>What it pays attention to</h2>
    <p class="lead">Each answer's share of the forest's decisions, for the top eight of 20.</p>
    <ul>
      {#each top as { field, importance } (field)}
        <li>
          <span>{LABELS[field]}</span>
          <span class="bar">
            <span class="right" style:width="{(importance / largest) * 100}%"></span>
          </span>
          <span class="value">{percent(importance)}</span>
        </li>
      {/each}
    </ul>
  </div>
</section>

<style>
  section {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 24rem), 1fr));
    gap: 3rem clamp(2rem, 6vw, 6rem);
  }

  .lead {
    max-width: 55ch;
    margin-block: 0.8rem 1.4rem;
  }

  .legend {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.8rem;
    font-size: 0.9rem;
  }

  .legend span {
    width: 12px;
    height: 12px;
    border-radius: 3px;
  }

  .legend .wrong {
    margin-left: 0.8rem;
  }

  .right {
    background: var(--blue);
  }

  .wrong {
    background: var(--red);
  }

  .group {
    margin-bottom: 1.2rem;
  }

  .split {
    display: flex;
    gap: 2px;
    height: 20px;
    margin-block: 0.35rem;
  }

  .split span:last-child {
    border-radius: 0 4px 4px 0;
  }

  dl {
    display: flex;
    gap: 2.5rem;
  }

  dt {
    font-size: 0.9rem;
    color: var(--ink-soft);
  }

  dd {
    font-weight: 700;
  }

  li {
    display: grid;
    grid-template-columns: 8.5rem minmax(0, 1fr) 2.8rem;
    align-items: center;
    gap: 0.9rem;
    padding-block: 0.4rem;
  }

  .bar span {
    display: block;
    height: 16px;
    border-radius: 0 4px 4px 0;
  }

  .value {
    text-align: right;
    font-variant-numeric: tabular-nums;
  }
</style>
