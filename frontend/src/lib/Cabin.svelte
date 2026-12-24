<script lang="ts">
  interface Props {
    votes: boolean[]
    selected: number
    /** 0 is smooth air, 1 is heavy turbulence. */
    turbulence: number
    onselect: (tree: number) => void
  }
  let { votes, selected, turbulence, onselect }: Props = $props()

  // 40 rows, two seats on one side of the aisle and three on the other.
  const ACROSS = 5
  const PITCH = 21
  const seats = Array.from({ length: 200 }, (_, tree) => {
    const row = Math.floor(tree / ACROSS)
    const place = tree % ACROSS
    return { tree, row, x: 168 + row * PITCH, y: 286 + place * 22 + (place > 1 ? 18 : 0) }
  })
  const chosen = $derived(seats[selected]!)
  const yes = $derived(votes.filter(Boolean).length)

  function pick(event: MouseEvent) {
    const seat = (event.target as Element).closest<SVGElement>('[data-tree]')
    if (seat) onselect(Number(seat.dataset.tree))
  }
</script>

<div class="scroller">
  <!-- Keyboard users choose trees with the buttons in the tree panel. -->
  <!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_noninteractive_element_interactions -->
  <svg
    viewBox="0 -70 1200 600"
    role="img"
    aria-label="Aircraft cabin with 200 seats, one per tree. {yes} trees vote satisfied, {votes.length - yes} vote neutral or dissatisfied."
    onclick={pick}
    style:--shake="{turbulence * 3.5}px"
  >
    <g class="arrive">
      <g class="fly">
        <g class="wings">
          <path d="M520 275 L742 -40 L812 -40 L700 275Z" />
          <path d="M520 420 L742 735 L812 735 L700 420Z" />
          <path d="M1050 285 L1132 168 L1172 168 L1138 300Z" />
          <path d="M1050 410 L1132 527 L1172 527 L1138 395Z" />
          <rect x="560" y="122" width="88" height="40" rx="18" />
        </g>
        <path
          class="hull"
          d="M22 347.5 C40 296 96 262 172 262 L1000 262 C1080 264 1150 312 1184 340 Q1190 347.5 1184 355 C1150 383 1080 431 1000 433 L172 433 C96 433 40 399 22 347.5Z"
        />
        <path class="cockpit" d="M52 334 C66 310 84 297 104 289 L112 308 C96 315 86 324 78 336Z" />
        <path class="cockpit" d="M52 361 C66 385 84 398 104 406 L112 387 C96 380 86 371 78 359Z" />
        <rect class="floor" x="152" y="274" width="866" height="147" rx="20" />
        {#each seats as { tree, row, x, y } (tree)}
          <g
            class={['seat', votes[tree] ? 'yes' : 'no']}
            data-tree={tree}
            transform="translate({x} {y})"
            style:--delay="{row * 13}ms"
          >
            <rect class="hit" x="-3" y="-2.5" width={PITCH} height="22" />
            <g class="shape">
              <rect class="cushion" x="0.75" y="1.25" width="10.5" height="14.5" rx="3" />
              <rect class="back" x="11.5" y="0" width="3.5" height="17" rx="1.75" />
            </g>
          </g>
        {/each}
        <rect
          class="ring"
          x="-3.5"
          y="-3.5"
          width="22"
          height="24"
          rx="6"
          style:transform="translate({chosen.x}px, {chosen.y}px)"
        />
      </g>
    </g>
  </svg>
</div>

<style>
  .scroller {
    overflow-x: auto;
    overflow-y: hidden;
    scrollbar-width: none;
  }

  svg {
    display: block;
    width: 100%;
    min-width: 820px;
    max-width: 1500px;
    margin-inline: auto;
  }

  .arrive {
    animation: arrive 1.6s cubic-bezier(0.16, 1, 0.3, 1) backwards;
  }

  .fly {
    animation: fly 2.6s ease-in-out infinite;
  }

  .wings {
    fill: #dbe5f0;
  }

  .hull {
    fill: #fff;
  }

  .cockpit {
    fill: var(--ink);
  }

  .floor {
    fill: var(--cabin);
  }

  .seat {
    cursor: pointer;
  }

  .hit {
    fill: transparent;
  }

  .shape {
    transform-box: fill-box;
    transform-origin: center;
  }

  .shape rect {
    stroke-width: 1.4;
    transition:
      fill 0.3s var(--delay),
      stroke 0.3s var(--delay);
  }

  .yes .shape {
    animation: stand 0.5s var(--delay) cubic-bezier(0.34, 1.7, 0.5, 1);
  }

  .no .shape {
    animation: slump 0.5s var(--delay) ease-out;
  }

  .yes .cushion {
    fill: var(--marigold);
    stroke: var(--marigold);
  }

  .yes .back {
    fill: #ffd169;
    stroke: #ffd169;
  }

  .no .shape rect {
    fill: transparent;
    stroke: #7e90b8;
  }

  .seat:hover .shape rect {
    stroke: #fff;
    transition-delay: 0s;
  }

  .ring {
    fill: none;
    stroke: #fff;
    stroke-width: 2.5;
    pointer-events: none;
    transition: transform 0.35s cubic-bezier(0.3, 1.3, 0.5, 1);
  }

  @keyframes arrive {
    from {
      transform: translateX(110%);
    }
  }

  @keyframes fly {
    0%,
    100% {
      transform: translate(0, 0);
    }
    20% {
      transform: translate(0, calc(var(--shake) * -1));
    }
    45% {
      transform: translate(calc(var(--shake) * 0.4), var(--shake));
    }
    70% {
      transform: translate(0, calc(var(--shake) * -0.6));
    }
  }

  @keyframes stand {
    from {
      transform: scale(0.3);
    }
  }

  @keyframes slump {
    from {
      transform: scale(1.35);
    }
  }
</style>
