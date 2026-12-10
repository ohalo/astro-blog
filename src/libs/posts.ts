import { getCollection, type CollectionEntry } from 'astro:content'

const prod = import.meta.env.PROD

/**
 * `getBlogCollection`（astro-pure）的签名用了 `CollectionKey` 全集，
 * 返回值是 `CollectionEntry<'blog' | 'docs'>[]`，导致消费端访问只存在于
 * blog schema 的 `difficulty` / 必选 `publishDate` 时报类型错误。
 * 这里做同样逻辑（按环境过滤 draft）但把类型收窄到 `CollectionEntry<'blog'>`。
 */
export async function getBlogPosts(): Promise<CollectionEntry<'blog'>[]> {
  return getCollection('blog', ({ data }) => (prod ? !data.draft : true))
}

/** 与 `sortMDByDate` 行为一致的 blog 专用版本，保留 `CollectionEntry<'blog'>` 类型。 */
export function sortPostsByDate(posts: CollectionEntry<'blog'>[]): CollectionEntry<'blog'>[] {
  return posts.sort((a, b) => {
    const aDate = new Date(a.data.updatedDate ?? a.data.publishDate ?? 0).valueOf()
    const bDate = new Date(b.data.updatedDate ?? b.data.publishDate ?? 0).valueOf()
    return bDate - aDate
  })
}
