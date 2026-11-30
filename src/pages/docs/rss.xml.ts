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
  '/src/content/docs/**/*.{jpeg,jpg,png,gif,avif,webp}' // add more image formats if needed
)

const renderContent = async (post: CollectionEntry<'docs'>, site: URL) => {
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
          const imagePathPrefix = `/src/content/docs/${post.id}/${node.url.replace('./', '')}`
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

const GET = async (context: AstroGlobal) => {
  const allPostsByDate = sortMDByDate(await getBlogCollection('docs')) as CollectionEntry<'docs'>[]
  const siteUrl = context.site ?? new URL(import.meta.env.SITE)

  return rss({
    // Basic configs
    trailingSlash: false,
    xmlns: { h: 'http://www.w3.org/TR/html4/' },
    stylesheet: '/scripts/pretty-feed-v3.xsl',

    // Contents
    title: config.title,
    description: config.description,
    site: import.meta.env.SITE,
    items: await Promise.all(
      allPostsByDate.map(async (post) => ({
        link: `/docs/${post.id}`,
        content: await renderContent(post, siteUrl),
        ...post.data
      }))
    )
  })
}

export { GET }
