
import { create } from 'zustand'
import { messageContentSchema } from '@/schemas/chat'
import type { ChatMessage, ChatSummary, UserProfile } from '@/types/chat'

const makeId = () => Math.random().toString(36).slice(2, 10)

// Generate chat title from the first user message
const generateChatTitle = (message: string) => {
  const cleaned = message.trim().replace(/\s+/g, ' ')

  return cleaned.length > 40
    ? `${cleaned.slice(0, 40)}...`
    : cleaned
}

// No hardcoded chats
const seedChats: ChatSummary[] = []

interface ChatState {
  sidebarCollapsed: boolean
  chats: ChatSummary[]
  activeChatId: string | null
  user: UserProfile

  toggleSidebar: () => void
  createChat: () => void
  selectChat: (id: string) => void
  sendMessage: (content: string) => { success: boolean; error?: string }
}

export const useChatStore = create<ChatState>((set, get) => ({
  sidebarCollapsed: false,
  chats: seedChats,
  activeChatId: null,

  user: {
    name: 'User',
    plan: 'Free plan',
    initial: 'S',
  },

  toggleSidebar: () =>
    set((s) => ({
      sidebarCollapsed: !s.sidebarCollapsed,
    })),

  createChat: () =>
    set({
      activeChatId: null,
    }),

  selectChat: (id) =>
    set({
      activeChatId: id,
    }),

  sendMessage: (content) => {
    // Validate message
    const parsed = messageContentSchema.safeParse(content)

    if (!parsed.success) {
      return {
        success: false,
        error: parsed.error.issues[0]?.message ?? 'Invalid message',
      }
    }

    const trimmed = parsed.data

    const { activeChatId, chats } = get()

    // Gather last 5 messages from the same conversation
    let historyPayload: { role: string; content: string }[] = []

    if (activeChatId) {
      const activeChat = chats.find(
        (c) => c.id === activeChatId
      )

      if (activeChat) {
        historyPayload = activeChat.messages
          .filter((m) => m.content !== 'Thinking...')
          .slice(-5)
          .map((m) => ({
            role: m.role,
            content: m.content,
          }))
      }
    }

    // Create user message
    const userMsg: ChatMessage = {
      id: makeId(),
      role: 'user',
      content: trimmed,
      createdAt: Date.now(),
    }

    // Create temporary assistant message
    const assistantMsg: ChatMessage = {
      id: makeId(),
      role: 'assistant',
      content: 'Thinking...',
      createdAt: Date.now() + 1,
    }

    let targetChatId = activeChatId

    // If an existing chat is active, append messages
    if (activeChatId) {
      set({
        chats: chats.map((c) =>
          c.id === activeChatId
            ? {
                ...c,
                messages: [
                  ...c.messages,
                  userMsg,
                  assistantMsg,
                ],
                updatedAt: Date.now(),
              }
            : c
        ),
      })
    } else {
      // Create a new chat with a dynamic title
      const newChat: ChatSummary = {
        id: makeId(),
        title: generateChatTitle(trimmed),
        updatedAt: Date.now(),
        messages: [
          userMsg,
          assistantMsg,
        ],
      }

      targetChatId = newChat.id

      set({
        chats: [newChat, ...chats],
        activeChatId: newChat.id,
      })
    }

    // Send request to backend
    fetch('http://localhost:8000/chat', {
      method: 'POST',

      headers: {
        'Content-Type': 'application/json',
      },

      body: JSON.stringify({
        query: trimmed,
        history: historyPayload,
      }),
    })
      .then((res) => {
        if (!res.ok) {
          throw new Error('Network response was not ok')
        }

        return res.json()
      })
      .then((data) => {
        set((state) => ({
          chats: state.chats.map((c) =>
            c.id === targetChatId
              ? {
                  ...c,
                  messages: c.messages.map((m) =>
                    m.id === assistantMsg.id
                      ? {
                          ...m,
                          content:
                            data.answer || JSON.stringify(data),
                        }
                      : m
                  ),
                }
              : c
          ),
        }))
      })
      .catch((err) => {
        console.error('Chat API error:', err)

        set((state) => ({
          chats: state.chats.map((c) =>
            c.id === targetChatId
              ? {
                  ...c,
                  messages: c.messages.map((m) =>
                    m.id === assistantMsg.id
                      ? {
                          ...m,
                          content:
                            '❌ Error connecting to backend API.',
                        }
                      : m
                  ),
                }
              : c
          ),
        }))
      })

    return {
      success: true,
    }
  },
}))
