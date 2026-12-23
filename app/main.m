/*
Jarvis.app (Phase 7 step 5): one click in the Dock = the HUD on the whole screen, and Jarvis listens.
Quit the app (Command+Q, or close the window) = Jarvis says goodbye and the microphone goes off.

What it does, and nothing more:
  1. asks macOS for the microphone (the permission belongs to this app, no longer to Terminal)
  2. starts  .venv/bin/python -m jarvis --listen  in the Jarvis folder; output in ~/Library/Logs/Jarvis/jarvis.log
  3. shows http://127.0.0.1:8765/hud (the village service of `python -m jarvis.autostart`)
  4. Jarvis stops by himself? Start him again, at most 3 times in 5 minutes
  5. at the end: Control+C to Jarvis, so he closes the microphone himself; only when he does not react: harder

Built by build_app.py, which writes the place of the Jarvis folder into the app (Info.plist, "JarvisFolder").
Objective-C and not Swift: on sir's Mac the Swift part of Apple's command line tools is broken (23 Dec 2026,
"redefinition of module 'SwiftBridging'"). The Objective-C compiler does not use that part: nothing to repair.
*/

#import <AVFoundation/AVFoundation.h>
#import <Cocoa/Cocoa.h>
#import <WebKit/WebKit.h>
#include <signal.h>

static const NSUInteger MAX_STARTS = 3;
static const NSTimeInterval STARTS_WITHIN_S = 300;

static NSString *setting(NSString *key) {                      // from Info.plist
    return [[NSBundle mainBundle] objectForInfoDictionaryKey:key] ?: @"";
}

static void later(double seconds, dispatch_block_t action) {
    dispatch_time_t moment = dispatch_time(DISPATCH_TIME_NOW, (int64_t)(seconds * NSEC_PER_SEC));
    dispatch_after(moment, dispatch_get_main_queue(), action);
}

static void tellSir(NSString *title, NSString *text) {
    NSAlert *alert = [[NSAlert alloc] init];
    alert.messageText = title;
    alert.informativeText = text;
    [alert runModal];
}

// ---------------------------------------------------------------- Jarvis himself (the Python program)
@interface JarvisProcess : NSObject
@property(strong) NSTask *task;
@property(strong) NSMutableArray<NSDate *> *starts;
@property(copy) dispatch_block_t whenStopped;                  // set = we are leaving: no new start any more
- (BOOL)alreadyRuns;
- (void)start;
- (void)stop:(dispatch_block_t)done;
@end

@implementation JarvisProcess

- (instancetype)init {
    if ((self = [super init])) self.starts = [NSMutableArray array];
    return self;
}

/// Is there already one, for example in a terminal? Two would both answer.
- (BOOL)alreadyRuns {
    NSTask *search = [[NSTask alloc] init];
    search.executableURL = [NSURL fileURLWithPath:@"/usr/bin/pgrep"];
    search.arguments = @[ @"-f", @"jarvis --listen" ];
    search.standardOutput = [NSFileHandle fileHandleWithNullDevice];
    if (![search launchAndReturnError:nil]) return NO;
    [search waitUntilExit];
    return search.terminationStatus == 0;
}

- (NSFileHandle *)logFile {
    NSFileManager *files = [NSFileManager defaultManager];
    NSString *folder = [NSHomeDirectory() stringByAppendingPathComponent:@"Library/Logs/Jarvis"];
    NSString *path = [folder stringByAppendingPathComponent:@"jarvis.log"];
    [files createDirectoryAtPath:folder withIntermediateDirectories:YES attributes:nil error:nil];
    if (self.starts.count <= 1) {                              // a new log per click, not per restart
        [files createFileAtPath:path contents:nil attributes:nil];
    }
    NSFileHandle *file = [NSFileHandle fileHandleForWritingAtPath:path];
    [file seekToEndOfFile];
    return file ?: [NSFileHandle fileHandleWithNullDevice];
}

- (void)start {
    NSMutableArray<NSDate *> *recent = [NSMutableArray array];
    for (NSDate *moment in self.starts) {
        if (-moment.timeIntervalSinceNow < STARTS_WITHIN_S) [recent addObject:moment];
    }
    self.starts = recent;
    if (self.whenStopped || recent.count >= MAX_STARTS) return;
    [recent addObject:[NSDate date]];

    NSString *folder = setting(@"JarvisFolder");
    NSMutableDictionary *environment = [[[NSProcessInfo processInfo] environment] mutableCopy];
    environment[@"PATH"] = @"/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin";
    environment[@"PYTHONIOENCODING"] = @"utf-8";
    NSFileHandle *log = [self logFile];

    NSTask *jarvis = [[NSTask alloc] init];
    jarvis.executableURL = [NSURL fileURLWithPath:[folder stringByAppendingPathComponent:@".venv/bin/python"]];
    jarvis.arguments = @[ @"-u", @"-m", @"jarvis", @"--listen" ];
    jarvis.currentDirectoryURL = [NSURL fileURLWithPath:folder];
    jarvis.environment = environment;
    jarvis.standardOutput = log;
    jarvis.standardError = log;
    jarvis.standardInput = [NSFileHandle fileHandleWithNullDevice];
    __weak JarvisProcess *me = self;
    jarvis.terminationHandler = ^(NSTask *ended) {
        dispatch_async(dispatch_get_main_queue(), ^{ [me ended]; });
    };
    NSError *error = nil;
    if ([jarvis launchAndReturnError:&error]) {
        self.task = jarvis;
    } else {
        tellSir(@"Jarvis does not start",
                [NSString stringWithFormat:@"%@\n\nFolder: %@\nDid you move it? Then run build_app.py again.",
                                           error.localizedDescription, folder]);
    }
}

- (void)ended {
    self.task = nil;
    if (self.whenStopped) {
        self.whenStopped();
    } else {
        later(2, ^{ [self start]; });
    }
}

/// Like Control+C in a terminal. The first one only silences him when he is just answering, the second one ends him.
- (void)stop:(dispatch_block_t)done {
    self.whenStopped = done;
    NSTask *jarvis = self.task;
    if (!jarvis.running) {
        done();
        return;
    }
    [jarvis interrupt];
    later(5, ^{ if (jarvis.running) [jarvis interrupt]; });
    later(10, ^{ if (jarvis.running) [jarvis terminate]; });
    later(13, ^{ if (jarvis.running) kill(jarvis.processIdentifier, SIGKILL); });
}

@end

// ---------------------------------------------------------------- the window
@interface AppDelegate : NSObject <NSApplicationDelegate, WKNavigationDelegate>
@property(strong) JarvisProcess *jarvis;
@property(strong) NSWindow *window;
@property(strong) WKWebView *web;
@end

@implementation AppDelegate

- (void)applicationDidFinishLaunching:(NSNotification *)notification {
    self.jarvis = [[JarvisProcess alloc] init];
    [self buildMenu];
    [self buildWindow];
    [NSApp activateIgnoringOtherApps:YES];
    // The folder is on the Desktop: this makes macOS ask for it now, in the name of Jarvis.
    NSString *folder = setting(@"JarvisFolder");
    if (![[NSFileManager defaultManager] contentsOfDirectoryAtPath:folder error:nil]) {
        tellSir(@"I may not read the Jarvis folder",
                [folder stringByAppendingString:@"\n\nAllow it in System Settings, Privacy & Security, Files and "
                                                @"Folders, Jarvis. Then open Jarvis again."]);
        return;
    }
    [AVCaptureDevice requestAccessForMediaType:AVMediaTypeAudio completionHandler:^(BOOL allowed) {
        dispatch_async(dispatch_get_main_queue(), ^{ [self startJarvis:allowed]; });
    }];
}

- (void)startJarvis:(BOOL)microphone {
    if (!microphone) {
        tellSir(@"I may not use the microphone", @"Allow it in System Settings, Privacy & Security, Microphone, "
                                                 @"Jarvis. Then open Jarvis again.");
    } else if ([self.jarvis alreadyRuns]) {
        tellSir(@"Jarvis already runs", @"Probably in a terminal. Stop him there with Control+C, then open this app "
                                        @"again. Until then you see that one.");
    } else {
        [self.jarvis start];
    }
}

- (void)buildWindow {
    NSColor *navy = [NSColor colorWithSRGBRed:10 / 255.0 green:14 / 255.0 blue:38 / 255.0 alpha:1];
    NSScreen *screen = [NSScreen mainScreen];
    NSRect frame = screen ? screen.visibleFrame : NSMakeRect(0, 0, 1280, 800);
    NSWindowStyleMask style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable
        | NSWindowStyleMaskResizable | NSWindowStyleMaskFullSizeContentView;
    self.window = [[NSWindow alloc] initWithContentRect:frame styleMask:style backing:NSBackingStoreBuffered defer:NO];
    self.window.title = @"Jarvis";
    self.window.titleVisibility = NSWindowTitleHidden;
    self.window.titlebarAppearsTransparent = YES;
    self.window.releasedWhenClosed = NO;
    self.window.backgroundColor = navy;
    self.window.collectionBehavior = NSWindowCollectionBehaviorFullScreenPrimary;
    self.web = [[WKWebView alloc] initWithFrame:frame configuration:[[WKWebViewConfiguration alloc] init]];
    self.web.navigationDelegate = self;
    self.web.underPageBackgroundColor = navy;
    self.window.contentView = self.web;
    [self.window makeKeyAndOrderFront:nil];
    [self loadHud];
    dispatch_async(dispatch_get_main_queue(), ^{ [self.window toggleFullScreen:nil]; });
}

- (void)buildMenu {
    NSEventModifierFlags command = NSEventModifierFlagCommand;
    NSArray *menus = @[
        @[ @"Jarvis", @[ @"Hide Jarvis", @"hide:", @"h", @(command) ],
           @[ @"Quit Jarvis", @"terminate:", @"q", @(command) ] ],
        @[ @"View", @[ @"Reload", @"reload:", @"r", @(command) ],
           @[ @"Full Screen", @"toggleFullScreen:", @"f", @(command | NSEventModifierFlagControl) ] ],
        @[ @"Window", @[ @"Minimize", @"performMiniaturize:", @"m", @(command) ],
           @[ @"Close", @"performClose:", @"w", @(command) ] ],
    ];
    NSMenu *bar = [[NSMenu alloc] initWithTitle:@""];
    for (NSArray *description in menus) {
        NSMenu *menu = [[NSMenu alloc] initWithTitle:description[0]];
        for (NSUInteger i = 1; i < description.count; i++) {
            NSArray *line = description[i];
            SEL action = NSSelectorFromString(line[1]);
            NSMenuItem *item = [menu addItemWithTitle:line[0] action:action keyEquivalent:line[2]];
            item.keyEquivalentModifierMask = [line[3] unsignedIntegerValue];
        }
        [bar addItemWithTitle:description[0] action:nil keyEquivalent:@""].submenu = menu;
    }
    [NSApp setMainMenu:bar];
}

// The page: only our own server, and try again while that is still starting
- (void)loadHud {
    [self.web loadRequest:[NSURLRequest requestWithURL:[NSURL URLWithString:setting(@"JarvisHUD")]]];
}

- (void)webView:(WKWebView *)webView decidePolicyForNavigationAction:(WKNavigationAction *)navigationAction
    decisionHandler:(void (^)(WKNavigationActionPolicy))decisionHandler {
    NSURL *address = navigationAction.request.URL, *hud = [NSURL URLWithString:setting(@"JarvisHUD")];
    BOOL ours = [address.host isEqualToString:hud.host] && [address.port isEqualToNumber:hud.port];
    decisionHandler(ours ? WKNavigationActionPolicyAllow : WKNavigationActionPolicyCancel);
}

- (void)webView:(WKWebView *)webView didFailProvisionalNavigation:(WKNavigation *)navigation
    withError:(NSError *)error {
    later(2, ^{ [self loadHud]; });
}

- (void)webViewWebContentProcessDidTerminate:(WKWebView *)webView {
    [self loadHud];
}

// Leaving
- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication *)sender {
    return YES;
}

- (NSApplicationTerminateReply)applicationShouldTerminate:(NSApplication *)sender {
    [self.window orderOut:nil];
    [self.jarvis stop:^{
        dispatch_async(dispatch_get_main_queue(), ^{ [NSApp replyToApplicationShouldTerminate:YES]; });
    }];
    return NSTerminateLater;
}

@end

int main(void) {
    @autoreleasepool {
        NSApplication *application = [NSApplication sharedApplication];
        AppDelegate *delegate = [[AppDelegate alloc] init];
        application.delegate = delegate;                       // a weak reference: `delegate` lives as long as main()
        [application setActivationPolicy:NSApplicationActivationPolicyRegular];
        [application run];
    }
    return 0;
}
