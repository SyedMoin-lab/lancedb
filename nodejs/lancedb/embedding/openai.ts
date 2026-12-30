// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The LanceDB Authors

import type OpenAI from "openai";
import type { EmbeddingCreateParams } from "openai/resources/index";
import { Float, Float32 } from "../arrow";
import {
  EmbeddingFunction,
  type FunctionOptions,
  batchTextsByTokenBudget,
  embedNonNullTexts,
  extractOrderedEmbeddings,
} from "./embedding_function";
import { registerBuiltIn } from "./registry";

// https://developers.openai.com/api/reference/resources/embeddings/methods/create/
const MAX_INPUTS_PER_REQUEST = 2048;
const MAX_TOKENS_PER_REQUEST = 300_000;
const MAX_TOKENS_PER_INPUT = 8192;

/**
 * Configuration options for {@link OpenAIEmbeddingFunction}.
 */
export type OpenAIOptions = {
  /** OpenAI API key. Defaults to `process.env.OPENAI_API_KEY`. */
  apiKey: string;
  /** Embedding model name. Defaults to `"text-embedding-ada-002"`. */
  model: EmbeddingCreateParams["model"];
  /**
   * Size of the returned vectors, sent as `dimensions` with each request. The
   * `text-embedding-3` models can shorten their vectors to it. Required for
   * models that aren't from OpenAI, such as one served behind `baseUrl`.
   */
  dimensions?: number;
  /**
   * Base URL of a service with an OpenAI-compatible API. Defaults to
   * `process.env.OPENAI_BASE_URL`, then to OpenAI.
   */
  baseUrl?: string;
};

export class OpenAIEmbeddingFunction extends EmbeddingFunction<
  string,
  Partial<OpenAIOptions>
> {
  #openai: OpenAI;
  #modelName: OpenAIOptions["model"];
  #dimensions?: number;

  /**
   * Custom endpoints these options make the function send data to.
   */
  static endpoints(options: FunctionOptions): string[] {
    return typeof options.baseUrl === "string" ? [options.baseUrl] : [];
  }

  constructor(
    optionsRaw: Partial<OpenAIOptions> = {
      model: "text-embedding-ada-002",
    },
  ) {
    super();
    const options = this.resolveVariables(optionsRaw);

    const openAIKey = options?.apiKey ?? process.env.OPENAI_API_KEY;
    if (!openAIKey) {
      throw new Error("OpenAI API key is required");
    }
    const modelName = options?.model ?? "text-embedding-ada-002";
    const dimensions = options?.dimensions;
    if (dimensions !== undefined) {
      if (!Number.isSafeInteger(dimensions) || dimensions <= 0) {
        throw new Error(
          `OpenAI dimensions must be a positive integer, got ${dimensions}`,
        );
      }
      if (modelName === "text-embedding-ada-002") {
        throw new Error(`Model ${modelName} does not support dimensions`);
      }
    }
    const baseUrl = options?.baseUrl;
    if (baseUrl !== undefined && typeof baseUrl !== "string") {
      throw new Error("OpenAI baseUrl must be a string");
    }

    /**
     * @type {import("openai").default}
     */
    // eslint-disable-next-line @typescript-eslint/naming-convention
    let Openai;
    try {
      // eslint-disable-next-line @typescript-eslint/no-var-requires
      Openai = require("openai");
    } catch {
      throw new Error("please install openai@^4.24.1 using npm install openai");
    }

    const configuration = {
      apiKey: openAIKey,
      baseURL: baseUrl,
    };

    this.#openai = new Openai(configuration);
    this.#modelName = modelName;
    this.#dimensions = dimensions;
  }

  protected getSensitiveKeys(): string[] {
    return ["apiKey"];
  }

  ndims(): number {
    if (this.#dimensions !== undefined) {
      return this.#dimensions;
    }
    switch (this.#modelName) {
      case "text-embedding-ada-002":
        return 1536;
      case "text-embedding-3-large":
        return 3072;
      case "text-embedding-3-small":
        return 1536;
      default:
        throw new Error(
          `Unknown model: ${this.#modelName}. Set the dimensions option to the size of its vectors`,
        );
    }
  }

  embeddingDataType(): Float {
    return new Float32();
  }

  async computeSourceEmbeddings(data: string[]): Promise<number[][]> {
    // OpenAI rejects the whole request if any input is an empty string.
    const texts = data.map((text) => (text === "" ? null : text)) as string[];
    return embedNonNullTexts(texts, (present) => this.#embed(present));
  }

  async #embed(data: string[]): Promise<number[][]> {
    const embeddings: number[][] = [];
    for (const input of batchTextsByTokenBudget(
      data,
      MAX_INPUTS_PER_REQUEST,
      MAX_TOKENS_PER_REQUEST,
      MAX_TOKENS_PER_INPUT,
    )) {
      const response = await this.#request(input);
      for (const embedding of extractOrderedEmbeddings(
        "OpenAI",
        response?.data,
        input.length,
      )) {
        embeddings.push(embedding);
      }
    }
    return embeddings;
  }

  async computeQueryEmbeddings(data: string): Promise<number[]> {
    if (typeof data !== "string") {
      throw new Error("Data must be a string");
    }
    const response = await this.#request(data);

    return extractOrderedEmbeddings("OpenAI", response?.data, 1)[0];
  }

  #request(input: string | string[]) {
    return this.#openai.embeddings.create({
      model: this.#modelName,
      input,
      dimensions: this.#dimensions,
    });
  }
}

registerBuiltIn("openai", OpenAIEmbeddingFunction);
