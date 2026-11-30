import type { AstroGlobal, ImageMetadata } from 'astro'
import { getImage } from 'astro:assets'
import type { CollectionEntry } from 'astro:content'
import rss from '@astrojs/rss'
import type { Root } from 'mdast'
import rehypeKatex from 'rehype-katex'
import rehypeStringify from 'rehype-stringify'
import remarkMath from 'remark-math'
import remarkParse from 'remark-parse'
import remarkRehype from 'remark-rehype'
import { unified } from 'unified'
import { visit } from 'unist-util-visit'

import { getBlogCollection, sortMDByDate } from 'astro-pure/server'
import config from 'virtual:config'

// Get dynamic import of images as a map collection
const imagesGlob = import.meta.glob<{ default: ImageMetadata }>(
  '/src/content/blog/**/*.{jpeg,jpg,png,gif,avif,webp}' // add more image formats if needed
)

const renderContent = async (post: CollectionEntry<'blog'>, site: URL) => {
  // RSS 阅读器没有站点 base：正文里的图片与站内链接都要补成绝对 URL。
  function remarkAbsolutizeUrls() {
    const absolute = (url: string) =>
      url.startsWith('/') && !url.startsWith('//') ? `${site}${url.replace(/^\//, '')}` : url
    /**
     * @param {Root} tree
     */
    return async (tree: Root) => {
      const promises: Promise<void>[] = []
      visit(tree, 'image', (node) => {
        if (node.url.startsWith('/images')) {
          node.url = absolute(node.url)
        } else {
          const imagePathPrefix = `/src/content/blog/${post.id}/${node.url.replace('./', '')}`
          const promise = imagesGlob[imagePathPrefix]?.().then(async (res) => {
            const imagePath = res?.default
            if (imagePath) {
              node.url = `${site}${(await getImage({ src: imagePath })).src.replace('/', '')}`
            }
          })
          if (promise) promises.push(promise)
        }
      })
      visit(tree, 'link', (node) => {
        node.url = absolute(node.url)
      })
      await Promise.all(promises)
    }
  }

  const file = await unified()
    .use(remarkParse)
    .use(remarkMath)
    .use(remarkAbsolutizeUrls)
    .use(remarkRehype)
    // RSS 阅读器不加载站点 KaTeX CSS，用 MathML 输出，避免正文残留裸 $...$
    .use(rehypeKatex, { output: 'mathml' })
    .use(rehypeStringify)
    .process(post.body)

  return String(file)
}

// RSS 只输出最近 N 篇：全站 1500+ 篇正文全量内嵌会让 rss.xml 膨胀到 20MB，
// 订阅客户端拉一次就几十 MB。30 篇足够覆盖订阅者的实际阅读窗口。
const RSS_ITEM_LIMIT = 30

const GET = async (context: AstroGlobal) => {
  const allPostsByDate = sortMDByDate(await getBlogCollection()) as CollectionEntry<'blog'>[]
  const siteUrl = context.site ?? new URL(import.meta.env.SITE)

  return rss({
    // Basic configs
    trailingSlash: false,
    stylesheet: '/scripts/pretty-feed-v3.xsl',

    // Contents
    title: config.title,
    description: config.description,
    site: import.meta.env.SITE,
    items: await Promise.all(
      allPostsByDate.slice(0, RSS_ITEM_LIMIT).map(async (post) => ({
        pubDate: post.data.publishDate,
        link: `/blog/${post.id}`,
        content: await renderContent(post, siteUrl),
        ...post.data
      }))
    )
  })
}

export { GET }
