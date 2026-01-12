#include <SDL3/SDL.h>
#include <cmath>

int main()
{   
    SDL_SetHint(SDL_HINT_VIDEO_DRIVER, "wayland");
    if (SDL_Init(SDL_INIT_VIDEO) < 0)
    {
        SDL_Log("SDL_Init failed (%d): %s",
                SDL_GetError());
        return 1;
    }
    SDL_Window *window = SDL_CreateWindow(
        "SDL3 Plot",
        800, 600,
        SDL_WINDOW_RESIZABLE);

    SDL_Renderer *renderer = SDL_CreateRenderer(window, nullptr);

    bool running = true;
    SDL_Event event;

    while (running)
    {
        while (SDL_PollEvent(&event))
        {
            if (event.type == SDL_EVENT_QUIT)
                running = false;
        }

        SDL_SetRenderDrawColor(renderer, 255, 255, 255, 255);
        SDL_RenderClear(renderer);

        SDL_SetRenderDrawColor(renderer, 0, 0, 0, 255);

        // axes
        SDL_RenderLine(renderer, 50, 550, 750, 550);
        SDL_RenderLine(renderer, 50, 50, 50, 550);

        // plot y = sin(x)
        for (int i = 0; i < 700; ++i)
        {
            double x1 = (i / 700.0) * 2.0 * M_PI;
            double x2 = ((i + 1) / 700.0) * 2.0 * M_PI;

            float y1 = 300.0f - 200.0f * std::sin(x1);
            float y2 = 300.0f - 200.0f * std::sin(x2);

            SDL_RenderLine(
                renderer,
                50.0f + i, y1,
                50.0f + i + 1.0f, y2);
        }

        SDL_RenderPresent(renderer);
        SDL_Delay(16);
    }

    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();
    return 0;
}
