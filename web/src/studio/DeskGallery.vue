<script setup lang="ts">
import { computed, ref, watch } from 'vue';
import { gallery } from './storage';
import { library, images, media, canImport, importing, importBrowser, type ImageItem } from './desk.js';
import AppIcon from '../components/AppIcon.vue';
import { studioText as st, studioLabel } from './copy.js';
const emit = defineEmits<{
  view: [image: ImageItem, collection: ImageItem[]];
}>();
const query = new URLSearchParams(location.search),
  oldCategory = query.get('category') || 'all';
const search = ref(''),
  category = ref(oldCategory),
  quantization = ref('all'),
  sort = ref(
    ['newest', 'oldest', 'largest', 'rating'].includes(query.get('sort') ?? '')
      ? query.get('sort')!
      : 'newest'
  ),
  date = ref('all');
const minRating = ref(0);
const terms = computed(() => search.value.trim().toLocaleLowerCase().split(/\s+/).filter(Boolean));
const searchSort = ref('relevance');
const order = computed({
  get: () => terms.value.length ? searchSort.value : sort.value,
  set: (value: string) => {
    if (terms.value.length) searchSort.value = value;
    else sort.value = value;
  },
});
const ranking = ref(new Map<string, number>());
const searching = ref(false);
const searchError = ref('');
const intent = computed(() => library.value.semantic && library.value.indexed ? search.value.trim() : '');

// The server returns nearest neighbors even for unrelated images. Keep a small
// group near the best score and above the query's background similarity.
function visualMatches(results: { id: string; score: number }[]) {
  const best = results[0]?.score ?? 0;
  const median = results[Math.floor(results.length / 2)]?.score ?? 0;
  const cutoff = Math.max(0.60, best - 0.045, results.length >= 12 ? median + 0.025 : 0);
  return new Map(results.slice(0, 24).filter(hit => hit.score >= cutoff).map(hit => [hit.id, hit.score]));
}

watch([intent, () => library.value.indexed], ([text], _, cleanup) => {
  ranking.value = new Map();
  searchError.value = '';
  searching.value = false;
  if (!text) return;
  if (new TextEncoder().encode(text).length > 768) {
    searchError.value = 'Showing text matches. Shorten the search to include image content.';
    return;
  }
  searching.value = true;
  const controller = new AbortController();
  const timer = window.setTimeout(async () => {
    try {
      const { results } = await gallery('search', { query: text }, controller.signal);
      if (!controller.signal.aborted) ranking.value = visualMatches(results);
    } catch {
      if (!controller.signal.aborted) searchError.value = 'Image search unavailable. Showing text matches only.';
    } finally {
      if (!controller.signal.aborted) searching.value = false;
    }
  }, 300);
  cleanup(() => { clearTimeout(timer); controller.abort(); });
});
const categories = computed(() => [...new Set(images.value.map((i) => i.category))].sort());
const filtered = computed(() => {
  const words = terms.value;
  const textMatches = new Set<string>();
  const today = new Date();
  today.setHours(0, 0, 0, 0);
  return images.value
    .filter((image) => {
      if (words.length) {
        const haystack = [image.title, image.prompt, image.seed, image.quantization, ...image.keywords]
          .join(' ').toLocaleLowerCase();
        if (words.every(word => haystack.includes(word))) textMatches.add(image.id);
        else if (!ranking.value.has(image.id)) return false;
      }
      const timestamp = image.created * 1000;
      const matchesDate =
        date.value === 'all' ||
        (date.value === 'today' && timestamp >= today.getTime()) ||
        (date.value === 'yesterday' &&
          timestamp >= today.getTime() - 86400000 &&
          timestamp < today.getTime()) ||
        (date.value === 'week' && timestamp >= today.getTime() - 7 * 86400000) ||
        (date.value === 'month' && timestamp >= today.getTime() - 30 * 86400000);
      return (
        (category.value === 'all' || image.category === category.value) &&
        (quantization.value === 'all' || image.quantization === quantization.value) &&
        image.rating >= minRating.value &&
        matchesDate
      );
    })
    .sort((a, b) => {
      if (order.value === 'relevance') {
        const direct = Number(textMatches.has(b.id)) - Number(textMatches.has(a.id));
        const score = (ranking.value.get(b.id) ?? 0) - (ranking.value.get(a.id) ?? 0);
        if (direct || score) return direct || score;
      }
      if (a.pinned !== b.pinned) return a.pinned ? -1 : 1;
      if (order.value === 'oldest') return a.created - b.created;
      if (order.value === 'largest') return b.width * b.height - a.width * a.height;
      if (order.value === 'rating') return b.rating - a.rating || b.created - a.created;
      return b.created - a.created;
    });
});
</script>
<template>
  <section :aria-label="st('Image gallery')">
    <div class="desk-gallery-filters island">
      <div class="desk-search">
        <AppIcon name="search" /><input
          v-model="search"
          class="form-control"
          type="search"
          :aria-label="st('Search images')"
          :placeholder="library.semantic ? 'Search images, prompts, keywords or seeds…' : 'Search prompts, keywords or seeds…'"
        />
      </div>
      <select v-model="category" class="form-select" :aria-label="st('Image category')">
        <option value="all">{{ st('All collections') }}</option>
        <option v-for="c in categories" :key="c" :value="c">{{ studioLabel(c) }}</option>
      </select>
      <select v-model="quantization" class="form-select" :aria-label="st('Render mode')">
        <option value="all">{{ st('All modes') }}</option>
        <option>Quality</option>
        <option>Speed</option>
        <option v-if="images.some(i => i.quantization === 'BF16')">BF16</option>
      </select>
      <select v-model="order" class="form-select" :aria-label="st('Sort images')">
        <option v-if="terms.length" value="relevance">Best matches</option>
        <option value="newest">{{ st('Newest first') }}</option>
        <option value="oldest">{{ st('Oldest first') }}</option>
        <option value="largest">{{ st('Largest first') }}</option>
        <option value="rating">{{ st('Highest rated') }}</option>
      </select>
      <select v-model="date" class="form-select" :aria-label="st('Date filter')">
        <option value="all">{{ st('All dates') }}</option>
        <option value="today">{{ st('Today') }}</option>
        <option value="yesterday">{{ st('Yesterday') }}</option>
        <option value="week">{{ st('Last 7 days') }}</option>
        <option value="month">{{ st('Last 30 days') }}</option>
      </select>
      <select v-model.number="minRating" class="form-select" :aria-label="st('Minimum rating')">
        <option :value="0">{{ st('Any rating') }}</option>
        <option v-for="n in 5" :key="n" :value="n">{{ st('{count}+ stars', { count: n }) }}</option>
      </select>
      <button v-if="canImport" class="desk-text-button" :disabled="importing" @click="importBrowser">
        {{ importing ? 'Importing…' : 'Import browser data' }}
      </button>
    </div>
    <div v-if="searchError || (searching && !filtered.length)" role="status" class="gallery-search-status">
      {{ searchError || 'Searching images…' }}
    </div>
    <div v-if="!filtered.length && !searching" class="desk-empty island">
      <AppIcon name="gallery" />
      <h2>{{ st('No images in this view') }}</h2>
      <p>{{ st('Try another filter, or generate your first image.') }}</p>
    </div>
    <div v-if="filtered.length" class="desk-gallery-grid" :aria-busy="searching">
      <button
        v-for="image in filtered"
        :key="image.id"
        class="desk-card-image"
        :style="{ '--ratio': image.width / image.height }"
        @click="emit('view', image, filtered)"
      >
        <img :src="media(image, 'thumb')" :alt="image.title || image.prompt"
          :width="image.width" :height="image.height" loading="lazy" />
        <span v-if="image.rating" class="desk-card-rating" role="img"
          :aria-label="image.rating + ' out of 5 stars'">{{ '★'.repeat(image.rating) }}</span>
        <span v-if="image.pinned" class="desk-card-pin" role="img" :aria-label="st('Pinned')">
          <AppIcon name="pin" />
        </span>
      </button>
    </div>
  </section>
</template>
